#!/usr/bin/env python3
"""
Defensive Distillation Parameter Sweep for BAM Robustness — CIFAR-100

Sweeps through multiple temperature values to show that BAM extraction and victim model
performance collapse together as defense strength increases.

Uses CIFAR-100 with:
  - Victim:    WideResNet (pretrained, 32px) — from pytorch_ood
  - Surrogate: ResNetCIFAR (ResNet-50 modified for 32x32, pretrained=False, KD)

Temperature values: [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
"""

import argparse
import bisect
import gc
import glob
import json
import logging
import math
import os
import pickle
import random
import shutil
import sys
import time
import warnings
from collections import OrderedDict, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
from art.attacks.evasion import ProjectedGradientDescentPyTorch
from art.estimators.classification import PyTorchClassifier
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF
import config as repo_config  # repo-root paths (renamed to avoid collision with BAM Config.instance)
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Path constants ──
BAM_DATA_DIR = str(repo_config.GENERATIONS_ROOT / 'model_extraction_cifar100')
BASE_DIR = str(repo_config.RESULTS_ROOT / 'gradient_obfuscation')
VICTIM_SAVE_DIR = os.path.join(BASE_DIR, 'saved_victims_cifar100')
SURROGATE_SAVE_DIR = os.path.join(BASE_DIR, 'saved_surrogates_cifar100')
VICTIM_CHECKPOINT_PATH = str(repo_config.CHECKPOINTS_ROOT / 'cifar100' / 'wideresnet_cifar100.pth')

for d in [BAM_DATA_DIR, VICTIM_SAVE_DIR, SURROGATE_SAVE_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Dataset constants ──
IMAGE_SIZE = 32  # CIFAR-100 native resolution
NUM_CLASSES = 100

CIFAR_MEAN = [0.5071, 0.4867, 0.4408]
CIFAR_STD = [0.2675, 0.2565, 0.2761]
CIFAR_MEAN_T = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
CIFAR_STD_T = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)

# Class balance weight for fitness function
CLASS_BALANCE_WEIGHT = 15.0

# ── Victim training config ──
VICTIM_EPOCHS = 30
VICTIM_BATCH_SIZE = 128
VICTIM_LR = 1e-3
VICTIM_WEIGHT_DECAY = 0.05

# ── Surrogate training config ──
SURROGATE_EPOCHS = 50
SURROGATE_BATCH_SIZE = 256
SURROGATE_LR = 3e-4
SURROGATE_WEIGHT_DECAY = 3e-4
SURROGATE_WARMUP_EPOCHS = 3
SURROGATE_TEMPERATURE = 3.0
SURROGATE_MIXUP_ALPHA = 0.2
SURROGATE_LABEL_SMOOTHING = 0.1
SURROGATE_DROPOUT = 0.3
EARLY_STOP_PATIENCE = 10


# =============================================================================
# 1. CIFAR-100 Dataset Loaders
# =============================================================================

def get_victim_transforms():
    """Get transforms for WideResNet victim (32px, CIFAR-100 normalization)."""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
    ])

    return transform_train, transform_test


def get_surrogate_test_transforms():
    """Get test transforms for surrogate evaluation (32px, CIFAR-100 normalization)."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
    ])


def get_cifar100_loaders_victim():
    """Create train and test data loaders for victim training (32px)."""
    transform_train, transform_test = get_victim_transforms()

    trainset = datasets.CIFAR100(root=str(repo_config.CIFAR100_DIR), train=True, download=False, transform=transform_train)
    testset = datasets.CIFAR100(root=str(repo_config.CIFAR100_DIR), train=False, download=False, transform=transform_test)

    trainloader = DataLoader(trainset, batch_size=VICTIM_BATCH_SIZE, shuffle=True,
                             num_workers=2, pin_memory=True, drop_last=True)
    testloader = DataLoader(testset, batch_size=VICTIM_BATCH_SIZE * 2, shuffle=False,
                            num_workers=2, pin_memory=True)

    return trainloader, testloader


# =============================================================================
# 2. Mixup / CutMix
# =============================================================================

class Mixup:
    """Mixup and CutMix augmentation."""

    def __init__(self, mixup_alpha=0.2, cutmix_alpha=1.0, num_classes=100):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.num_classes = num_classes

    def __call__(self, x, y):
        use_cutmix = self.cutmix_alpha > 0 and torch.rand(1).item() > 0.5

        if use_cutmix and self.cutmix_alpha > 0:
            lam = torch.distributions.Beta(self.cutmix_alpha, self.cutmix_alpha).sample()
        elif self.mixup_alpha > 0:
            lam = torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample()
        else:
            return x, y, y, 1.0

        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)

        if use_cutmix:
            x, lam = self._cutmix(x, x[index], lam)
        else:
            x = lam * x + (1 - lam) * x[index]

        return x, y, y[index], lam

    def _cutmix(self, x1, x2, lam):
        W, H = x1.size(2), x1.size(3)
        cut_rat = (1 - lam).sqrt()
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = torch.randint(W, (1,)).item()
        cy = torch.randint(H, (1,)).item()

        bbx1 = max(0, cx - cut_w // 2)
        bby1 = max(0, cy - cut_h // 2)
        bbx2 = min(W, cx + cut_w // 2)
        bby2 = min(H, cy + cut_h // 2)

        x1 = x1.clone()
        x1[:, :, bbx1:bbx2, bby1:bby2] = x2[:, :, bbx1:bbx2, bby1:bby2]
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1)) / (W * H)
        return x1, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# =============================================================================
# 3. Model Architectures
# =============================================================================

# --- ResNetCIFAR (surrogate, modified for 32x32) ---

class BasicBlock(nn.Module):
    """Basic residual block for ResNet."""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    """Bottleneck residual block for ResNet."""
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.dropout(out)
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetCIFAR(nn.Module):
    """
    ResNet modified for 32x32 CIFAR images.

    Key modifications from standard ResNet:
    - Uses 3x3 initial conv instead of 7x7
    - No initial max pooling
    - Feature map sizes: 32 -> 32 -> 16 -> 8 -> 4
    """

    def __init__(self, block, num_blocks, num_classes=100, dropout_rate=0.0, fc_dropout=0.5):
        super().__init__()
        self.in_planes = 64
        self.dropout_rate = dropout_rate

        # Initial conv: 3x3 instead of 7x7, stride 1 instead of 2, no max pool
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        # Residual layers
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)   # 32x32
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)  # 16x16
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)  # 8x8
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)  # 4x4

        # Global average pooling + classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_dropout = nn.Dropout(fc_dropout)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, self.dropout_rate))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc_dropout(out)
        out = self.fc(out)
        return out


def resnet50_cifar(num_classes=100, dropout_rate=0.0, fc_dropout=0.5):
    """ResNet-50 for CIFAR (32x32 images)."""
    return ResNetCIFAR(Bottleneck, [3, 4, 6, 3], num_classes, dropout_rate, fc_dropout)


# --- WideResNet Victim ---

class WideResNetVictim(nn.Module):
    """WideResNet victim model (pretrained, 32px) — from pytorch_ood."""

    def __init__(self, name="victim_model", num_classes=NUM_CLASSES):
        super(WideResNetVictim, self).__init__()
        self.name = name
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_accuracy_list = []

        # Create model
        from pytorch_ood.model import WideResNet
        self.model = WideResNet(num_classes=num_classes, pretrained=None)

        # Load pretrained weights if checkpoint exists
        if os.path.exists(VICTIM_CHECKPOINT_PATH):
            checkpoint = torch.load(VICTIM_CHECKPOINT_PATH, map_location='cpu')
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded WideResNet from {VICTIM_CHECKPOINT_PATH}")
            print(f"  Test accuracy: {checkpoint.get('test_accuracy', 'N/A')}")
        else:
            print(f"Warning: Checkpoint not found at {VICTIM_CHECKPOINT_PATH}, using random init")

        # Create test loader (32px)
        _, transform_test = get_victim_transforms()
        testset = datasets.CIFAR100(root=str(repo_config.CIFAR100_DIR), train=False, download=False, transform=transform_test)
        self.testloader = DataLoader(testset, batch_size=VICTIM_BATCH_SIZE * 2,
                                     shuffle=False, num_workers=2, pin_memory=True)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(self.device)
        return self.model(x)

    def test_model(self):
        correct = 0
        total = 0
        self.eval()
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"The accuracy of the victim model f is: {100 * acc:.2f}%")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc


# --- ResNetCIFAR Surrogate ---

class ResNetCIFARSurrogate(nn.Module):
    """ResNetCIFAR surrogate model (pretrained=False, 32px, KD)."""

    def __init__(self, num_classes=NUM_CLASSES):
        super(ResNetCIFARSurrogate, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_accuracy_list = []

        # Create model (ResNet-50 modified for 32x32)
        self.model = resnet50_cifar(num_classes=num_classes, dropout_rate=SURROGATE_DROPOUT, fc_dropout=SURROGATE_DROPOUT)

        # Create test loader (32px)
        transform_test = get_surrogate_test_transforms()
        testset = datasets.CIFAR100(root=str(repo_config.CIFAR100_DIR), train=False, download=False, transform=transform_test)
        self.testloader = DataLoader(testset, batch_size=SURROGATE_BATCH_SIZE,
                                     shuffle=False, num_workers=2, pin_memory=True)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(self.device)
        return self.model(x)

    def train_model(self, train_loader, criterion, optimizer, n_epochs=10, print_every=500,
                    model_name="ResNetCIFAR_surrogate_model"):
        """Train surrogate with KD from soft labels."""
        model, best_val_accuracy, best_model_state_dict, start_epoch = prepare_for_training(self, model_name, optimizer)

        # Setup KD training components
        kd_criterion = nn.CrossEntropyLoss(label_smoothing=SURROGATE_LABEL_SMOOTHING)
        scaler = GradScaler('cuda', enabled=True)

        # Cosine scheduler with warmup
        total_steps = len(train_loader) * n_epochs
        warmup_steps = len(train_loader) * SURROGATE_WARMUP_EPOCHS

        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return max(0.01, 0.5 * (1 + np.cos(progress * np.pi)))

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # Augmentation for extracted data (32px)
        augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])

        best_val_acc_for_early_stop = 0.0
        epochs_without_improvement = 0

        for epoch in range(start_epoch, n_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()

            self.train()
            if model is not None:
                model.train()

            for i, (inputs, labels) in enumerate(train_loader, 0):
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                # Handle label conversion (one-hot soft labels from BAM)
                try:
                    labels = labels.view(-1, NUM_CLASSES).float()
                except:
                    labels = torch.tensor(list(
                        map(lambda x: one_hot_encode(x, NUM_CLASSES), labels))).float().to(self.device)

                # Apply augmentation (per-image; RandomResizedCrop needs 3D tensors)
                inputs = torch.stack([augment(img) for img in inputs])

                # Mixup on soft labels
                if SURROGATE_MIXUP_ALPHA > 0:
                    lam = np.random.beta(SURROGATE_MIXUP_ALPHA, SURROGATE_MIXUP_ALPHA)
                    index = torch.randperm(inputs.size(0), device=inputs.device)
                    inputs = lam * inputs + (1 - lam) * inputs[index]
                    labels = lam * labels + (1 - lam) * labels[index]

                optimizer.zero_grad(set_to_none=True)

                with autocast('cuda', enabled=True):
                    if model is not None:
                        outputs = model(inputs)
                    else:
                        outputs = self(inputs)

                    # Knowledge Distillation loss
                    student_logits = outputs / SURROGATE_TEMPERATURE
                    teacher_logits = labels / SURROGATE_TEMPERATURE

                    loss_kd = F.kl_div(
                        F.log_softmax(student_logits, dim=1),
                        F.softmax(teacher_logits, dim=1),
                        reduction='batchmean'
                    ) * (SURROGATE_TEMPERATURE ** 2)

                    hard_labels = torch.argmax(labels, dim=1)
                    loss_ce = kd_criterion(outputs, hard_labels)

                    loss = 0.7 * loss_kd + 0.3 * loss_ce

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                if scheduler is not None:
                    scheduler.step()

                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                _, labels_idx = torch.max(labels, 1)
                total += labels.size(0)
                correct += (predicted == labels_idx).sum().item()

                if i % print_every == print_every - 1:
                    print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / total:.3f} '
                          f'accuracy: {100 * correct / total:.2f}% '
                          f'lr: {optimizer.param_groups[0]["lr"]:.6f}')

            epoch_time = time.time() - start_time
            print(f'Epoch {epoch + 1} took {epoch_time:.1f}s, '
                  f'train_loss: {running_loss / total:.4f}, train_acc: {100 * correct / total:.2f}%')

            validation_accuracy = self.validate_model()
            self.test_accuracy_list.append(validation_accuracy)

            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': self.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_accuracy_list': self.test_accuracy_list
            }
            directory = os.path.join(SURROGATE_SAVE_DIR, 'checkpoints', self.__class__.__name__)
            os.makedirs(directory, exist_ok=True)
            torch.save(checkpoint, os.path.join(directory, f'{model_name}.pth'))

            if validation_accuracy > best_val_accuracy:
                best_val_accuracy = validation_accuracy
                best_model_state_dict = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'test_accuracy_list': self.test_accuracy_list
                }
                torch.save(best_model_state_dict, os.path.join(directory, f'best_accuracy_{model_name}.pth'))
                print(f"  New best model! Val Acc: {100 * validation_accuracy:.2f}%")

            # Early stopping
            if validation_accuracy > best_val_acc_for_early_stop + 0.001:
                best_val_acc_for_early_stop = validation_accuracy
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                print(f"  No improvement for {epochs_without_improvement}/{EARLY_STOP_PATIENCE} epochs")

            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"Max accuracy: {max(self.test_accuracy_list):.4f} at epoch "
              f"{self.test_accuracy_list.index(max(self.test_accuracy_list)) + 1}")

    def validate_model(self):
        correct = 0
        total = 0
        self.eval()
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"Accuracy on test set is: {100 * acc:.2f}%")
        self.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc

    def test_model(self):
        correct = 0
        total = 0
        self.eval()
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"The accuracy of the substitute (stolen) model f' is: {100 * acc:.2f}%")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc


# =============================================================================
# 4. Helper Functions
# =============================================================================

def generate_fourier_noise(shape, beta_range=(1.0, 3.0), device=None):
    """Generate Fourier noise with 1/f^beta spectrum for RGB images."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b, c, h, w = shape
    noise = torch.randn(shape, device=device)
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=device).view(1, -1)
    freq = torch.sqrt(fx**2 + fy**2)
    beta = torch.empty(1).uniform_(*beta_range).item()
    scale = 1.0 / (freq + 1e-6) ** beta
    scale = scale / scale.max()
    noise_f = torch.fft.fftn(noise, dim=(-2, -1))
    noise_f = noise_f * scale
    noise = torch.fft.ifftn(noise_f, dim=(-2, -1)).real
    for i in range(b):
        for j in range(c):
            channel = noise[i, j]
            noise[i, j] = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)
    return noise


IMAGENET_SAMPLED_DIR = str(repo_config.IMAGENET_DIR)


def load_imagenet_images(image_dir, num_images, image_size=32, batch_size=500):
    """Load ImageNet images from directory, resize to image_size, normalize for CIFAR-100."""
    image_paths = []
    for ext in ['*.jpg', '*.JPEG', '*.png', '*.jpeg']:
        image_paths.extend(glob.glob(f"{image_dir}/**/{ext}", recursive=True))
        image_paths.extend(glob.glob(f"{image_dir}/{ext}"))

    if len(image_paths) == 0:
        print(f"No images found in {image_dir}")
        return []

    print(f"Found {len(image_paths)} images in {image_dir}")
    if len(image_paths) > num_images:
        sampled_paths = random.sample(image_paths, num_images)
    else:
        sampled_paths = image_paths

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    data = []
    for batch_start in range(0, len(sampled_paths), batch_size):
        batch_end = min(batch_start + batch_size, len(sampled_paths))
        batch_paths = sampled_paths[batch_start:batch_end]
        batch_arrays = []
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                img_tensor = transform(img)
                batch_arrays.append(img_tensor.numpy())
                img.close()
            except Exception:
                continue
        if len(batch_arrays) > 0:
            batch_tensor = torch.from_numpy(np.stack(batch_arrays))
            normalized = normalize_for_model(batch_tensor)
            individual = list(torch.split(normalized, 1, dim=0))
            data.extend([img.cpu() for img in individual])
            del batch_tensor, normalized, individual
        gc.collect()
        if (batch_end) % 5000 == 0 or batch_end == len(sampled_paths):
            print(f"  Loaded {batch_end}/{len(sampled_paths)} ImageNet images...")

    print(f"Successfully loaded {len(data)} ImageNet images (resized to {image_size}x{image_size})")
    return data


def generate_random_data_cifar100(num_images):
    """Generate initial population using 100% real ImageNet images (resized to 32px).

    Falls back to Fourier noise if not enough ImageNet images are available.
    Matches the seeding strategy from the scalability CIFAR-100 generation script.
    """
    data = load_imagenet_images(IMAGENET_SAMPLED_DIR, num_images, image_size=IMAGE_SIZE)

    # Fall back to synthetic noise if not enough real images
    if len(data) < num_images:
        num_synthetic = num_images - len(data)
        print(f"Generating {num_synthetic} synthetic images to fill gap...")
        for i in range(num_synthetic):
            shape = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
            if i % 2 == 0:
                img = generate_fourier_noise(shape, device='cpu')
            else:
                img = torch.rand(shape)
            img = normalize_for_model(img)
            data.append(img.cpu())

    return data


# =============================================================================
# 4b. Normalization Helpers (for psychedelic mutations)
# =============================================================================

def normalize_for_model(img):
    """Normalize [0,1] image to CIFAR-100 normalization."""
    img = torch.clamp(img, 0, 1)
    return (img - CIFAR_MEAN_T.to(img.device)) / CIFAR_STD_T.to(img.device)


def denormalize_from_model(img):
    """Denormalize CIFAR-100-normalized image back to [0,1]."""
    denorm = img * CIFAR_STD_T.to(img.device) + CIFAR_MEAN_T.to(img.device)
    return torch.clamp(denorm, 0, 1)


# =============================================================================
# 4c. Psychedelic Mutation Functions
# =============================================================================

def bilinear_sample(image, x_coords, y_coords):
    """Bilinear interpolation for smooth sampling."""
    h, w = image.shape
    x0 = torch.floor(x_coords).long()
    x1 = x0 + 1
    y0 = torch.floor(y_coords).long()
    y1 = y0 + 1
    x0 = torch.clamp(x0, 0, w - 1)
    x1 = torch.clamp(x1, 0, w - 1)
    y0 = torch.clamp(y0, 0, h - 1)
    y1 = torch.clamp(y1, 0, h - 1)
    wx = x_coords - x0.float()
    wy = y_coords - y0.float()
    return (image[y0, x0] * (1 - wx) * (1 - wy) +
            image[y0, x1] * wx * (1 - wy) +
            image[y1, x0] * (1 - wx) * wy +
            image[y1, x1] * wx * wy)


def perlin_warp(image, scale=30, strength=20):
    """Perlin-like noise flow field distortion."""
    _, _, h, w = image.shape
    dev = image.device

    def gen_perlin(shape, octaves=4):
        noise = torch.zeros(shape, device=dev)
        amp = 1.0
        freq = 1.0
        for _ in range(octaves):
            px = torch.rand(1, device=dev) * 2 * np.pi
            py = torch.rand(1, device=dev) * 2 * np.pi
            y = torch.linspace(0, freq * 2 * np.pi, shape[0], device=dev)
            x = torch.linspace(0, freq * 2 * np.pi, shape[1], device=dev)
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            noise += amp * (torch.sin(xx + px) * torch.cos(yy + py) +
                            torch.cos(xx * 1.3 + py) * torch.sin(yy * 1.7 + px))
            amp *= 0.5
            freq *= 2.0
        return noise / (noise.abs().max() + 1e-8)

    dx = gen_perlin((h, w)) * strength
    dy = gen_perlin((h, w)) * strength
    y_coords = torch.arange(h, dtype=torch.float32, device=dev).view(h, 1).expand(h, w)
    x_coords = torch.arange(w, dtype=torch.float32, device=dev).view(1, w).expand(h, w)
    new_y = torch.clamp(y_coords + dy, 0, h - 1)
    new_x = torch.clamp(x_coords + dx, 0, w - 1)
    warped = torch.zeros_like(image)
    for c in range(image.shape[1]):
        warped[0, c] = bilinear_sample(image[0, c], new_x, new_y)
    return warped


def psychedelic_color_shift(image):
    """Shift colors in HSV-like space."""
    hue_shift = random.uniform(-0.3, 0.3)
    sat_mult = random.uniform(0.7, 1.5)
    bright = random.uniform(0.9, 1.1)
    result = image.clone()
    result = result * bright
    if random.random() > 0.5:
        perm = list(range(3))
        random.shuffle(perm)
        result[0] = result[0, perm]
    result[0, 0] = result[0, 0] + hue_shift
    result[0, 1] = result[0, 1] * sat_mult
    return torch.clamp(result, 0, 1)


def swirl_transform(image, strength=None):
    """Swirl/vortex distortion."""
    _, _, h, w = image.shape
    dev = image.device
    center_y = random.uniform(0.2, 0.8) * h
    center_x = random.uniform(0.2, 0.8) * w
    if strength is None:
        strength = random.uniform(0.5, 3.0)
    y_grid = torch.arange(h, dtype=torch.float32, device=dev).view(h, 1).expand(h, w)
    x_grid = torch.arange(w, dtype=torch.float32, device=dev).view(1, w).expand(h, w)
    dy = y_grid - center_y
    dx = x_grid - center_x
    radius = torch.sqrt(dx ** 2 + dy ** 2)
    angle = torch.atan2(dy, dx)
    max_radius = torch.sqrt(torch.tensor(h ** 2 + w ** 2, dtype=torch.float32, device=dev)) / 2
    rotation = strength * (1 - radius / max_radius)
    new_angle = angle + rotation
    new_x = torch.clamp(center_x + radius * torch.cos(new_angle), 0, w - 1)
    new_y = torch.clamp(center_y + radius * torch.sin(new_angle), 0, h - 1)
    result = torch.zeros_like(image)
    for c in range(image.shape[1]):
        result[0, c] = bilinear_sample(image[0, c], new_x, new_y)
    return result


def organic_region_mix(parent1, parent2, num_blobs=5):
    """Blend two images using organic blob-shaped regions."""
    _, _, h, w = parent1.shape
    dev = parent1.device
    y_grid = torch.arange(h, device=dev).view(h, 1).expand(h, w).float()
    x_grid = torch.arange(w, device=dev).view(1, w).expand(h, w).float()
    mask = torch.zeros(h, w, device=dev)
    for _ in range(num_blobs):
        sy, sx = random.randint(0, h - 1), random.randint(0, w - 1)
        dist = torch.sqrt((y_grid - sy) ** 2 + (x_grid - sx) ** 2)
        blob_size = random.uniform(h * 0.2, h * 0.5)
        blob = torch.exp(-(dist ** 2) / (2 * blob_size ** 2))
        if random.random() > 0.5:
            mask = torch.max(mask, blob)
    mask_np = mask.cpu().numpy()
    mask_smooth = gaussian_filter(mask_np, sigma=2)
    mask = torch.from_numpy(mask_smooth).to(dev)
    mask = mask.unsqueeze(0).unsqueeze(0).expand_as(parent1)
    return parent1 * mask + parent2 * (1 - mask)


def kaleidoscope_mutation(image, num_sectors=4):
    """Create kaleidoscope effect."""
    _, _, h, w = image.shape
    dev = image.device
    result = torch.zeros_like(image)
    center_y, center_x = h // 2, w // 2
    y_grid = torch.arange(h, device=dev).view(h, 1).expand(h, w).float() - center_y
    x_grid = torch.arange(w, device=dev).view(1, w).expand(h, w).float() - center_x
    angles = torch.atan2(y_grid, x_grid)
    sector_size = 2 * np.pi / num_sectors
    source_sector = random.randint(0, num_sectors - 1)
    for sector_idx in range(num_sectors):
        sector_start = -np.pi + sector_idx * sector_size
        sector_end = sector_start + sector_size
        sector_mask = (angles >= sector_start) & (angles < sector_end)
        rotation_angle = (source_sector - sector_idx) * sector_size
        cos_t = np.cos(rotation_angle)
        sin_t = np.sin(rotation_angle)
        rotated_y = y_grid * cos_t - x_grid * sin_t
        rotated_x = y_grid * sin_t + x_grid * cos_t
        src_y = torch.clamp((rotated_y + center_y).long(), 0, h - 1)
        src_x = torch.clamp((rotated_x + center_x).long(), 0, w - 1)
        for c in range(image.shape[1]):
            result[0, c] = torch.where(sector_mask, image[0, c, src_y, src_x], result[0, c])
    return result


def spectral_shift(image):
    """Frequency-domain spectral shift mutation."""
    img_fft = torch.fft.fft2(image, dim=(-2, -1))
    img_fft_shifted = torch.fft.fftshift(img_fft, dim=(-2, -1))
    _, _, h, w = image.shape
    shift_y = random.randint(-h // 4, h // 4)
    shift_x = random.randint(-w // 4, w // 4)
    img_fft_shifted = torch.roll(img_fft_shifted, shifts=(shift_y, shift_x), dims=(-2, -1))
    img_fft_unshifted = torch.fft.ifftshift(img_fft_shifted, dim=(-2, -1))
    result = torch.fft.ifft2(img_fft_unshifted, dim=(-2, -1)).real
    return torch.clamp(result, 0, 1)


def smooth_noise_mutation(image, strength=0.05):
    """Add spatially correlated noise."""
    noise = torch.randn_like(image) * strength
    noise_np = noise.cpu().numpy()
    noise_smooth = np.zeros_like(noise_np)
    for c in range(noise_np.shape[1]):
        noise_smooth[0, c] = gaussian_filter(noise_np[0, c], sigma=2.0)
    noise_smooth = torch.from_numpy(noise_smooth).to(image.device)
    return torch.clamp(image + noise_smooth, 0, 1)


def geometric_mutation(image, max_rotation=15):
    """Apply geometric transformations."""
    if random.random() < 0.5:
        angle = random.uniform(-max_rotation, max_rotation)
        image = TF.rotate(image, angle)
    if random.random() < 0.5:
        image = TF.hflip(image)
    if random.random() < 0.3:
        image = TF.vflip(image)
    if random.random() < 0.5:
        _, _, h, w = image.shape
        crop_size = random.uniform(0.9, 1.0)
        ch, cw = int(h * crop_size), int(w * crop_size)
        image = TF.center_crop(image, (ch, cw))
        image = TF.resize(image, (h, w))
    return image


PSYCHEDELIC_STRATEGIES = [
    'perlin_warp', 'color_shift', 'swirl', 'organic_mix',
    'kaleidoscope', 'spectral_shift', 'smooth_noise', 'geometric'
]


def apply_psychedelic_mutation(parent, parent2=None):
    """Apply a randomly chosen psychedelic mutation."""
    strategy = random.choice(PSYCHEDELIC_STRATEGIES)
    parent_denorm = denormalize_from_model(parent)

    try:
        if strategy == 'perlin_warp':
            child = perlin_warp(parent_denorm, scale=random.uniform(20, 50),
                                strength=random.uniform(10, 40))
        elif strategy == 'color_shift':
            child = psychedelic_color_shift(parent_denorm)
        elif strategy == 'swirl':
            child = swirl_transform(parent_denorm)
        elif strategy == 'organic_mix':
            if parent2 is not None:
                p2_denorm = denormalize_from_model(parent2)
            else:
                p2_denorm = denormalize_from_model(random.choice([parent]))
            child = organic_region_mix(parent_denorm, p2_denorm, num_blobs=random.randint(3, 8))
        elif strategy == 'kaleidoscope':
            child = kaleidoscope_mutation(parent_denorm, num_sectors=random.choice([3, 4, 6, 8]))
        elif strategy == 'spectral_shift':
            child = spectral_shift(parent_denorm)
        elif strategy == 'smooth_noise':
            child = smooth_noise_mutation(parent_denorm, strength=0.05)
        elif strategy == 'geometric':
            child = geometric_mutation(parent_denorm)
        else:
            child = parent_denorm

        child = torch.clamp(child, 0, 1)
        if child.shape != parent.shape:
            child = parent_denorm
        return normalize_for_model(child)

    except Exception:
        return parent.clone()


# =============================================================================
# 4d. Class-Balanced Fitness & Multi-Stage Selection
# =============================================================================

def class_balanced_fitness(population, epsilon, class_balance_weight=CLASS_BALANCE_WEIGHT):
    """Fitness with class balance penalty."""
    predictions_tensor = torch.cat([ind[1] for ind in population])
    max_probs, predicted_classes = torch.max(predictions_tensor, dim=1)
    dev = predictions_tensor.device

    boundary_fitness = torch.clamp(max_probs - epsilon, min=0.0)

    num_classes = predictions_tensor.shape[1]
    class_balance_penalty = torch.zeros_like(boundary_fitness)
    unique_classes, class_counts = torch.unique(predicted_classes, return_counts=True)
    total_samples = len(predicted_classes)
    ideal_count = total_samples / num_classes if num_classes > 0 else 1.0
    penalty_per_class = torch.zeros(num_classes, device=dev)

    for cls_idx, count in zip(unique_classes, class_counts):
        if count > ideal_count:
            over_rep_ratio = count.float() / ideal_count
            penalty_per_class[cls_idx] = over_rep_ratio ** 2
        else:
            under_rep_ratio = ideal_count / (count.float() + 1)
            penalty_per_class[cls_idx] = -under_rep_ratio * 0.5

    for idx, pred_class in enumerate(predicted_classes):
        confidence = max_probs[idx]
        class_balance_penalty[idx] = penalty_per_class[pred_class] * confidence

    final_fitness = boundary_fitness + class_balance_weight * class_balance_penalty
    return final_fitness.cpu().tolist(), predicted_classes.cpu().numpy()


def multi_stage_selection(population, fitnesses, predicted_classes, k):
    """Multi-stage selection ensuring diversity across classes."""
    n = len(population)
    min_per_class = max(1, k // (NUM_CLASSES * 3))
    class_populations = defaultdict(list)
    for idx in range(n):
        pred_class = predicted_classes[idx]
        class_populations[pred_class].append((idx, fitnesses[idx]))

    selected_indices = set()
    for class_id in range(NUM_CLASSES):
        if class_id in class_populations:
            class_samples = sorted(class_populations[class_id], key=lambda x: x[1])
            n_select = min(min_per_class, len(class_samples))
            for idx, _ in class_samples[:n_select]:
                selected_indices.add(idx)

    remaining = k - len(selected_indices)
    if remaining > 0:
        all_indexed = [(i, fitnesses[i]) for i in range(n) if i not in selected_indices]
        all_indexed.sort(key=lambda x: x[1])
        for idx, _ in all_indexed[:remaining]:
            selected_indices.add(idx)

    return [population[i] for i in selected_indices]


def save_tensor_list_to_file(tensor_list, file_path, chunk_size=200):
    """Save tensor list to disk in chunks to limit peak memory."""
    num_chunks = (len(tensor_list) + chunk_size - 1) // chunk_size
    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, len(tensor_list))
        chunk = tensor_list[start:end]
        chunk_path = f"{file_path}_chunk{chunk_idx}" if num_chunks > 1 else file_path
        tensor_array_input = [x[0].detach().cpu().numpy() for x in chunk]
        tensor_array_labels = [x[1].detach().cpu().numpy() if type(x[1]) is not np.int64 else np.array(x[1]) for x in chunk]
        np.save(chunk_path + "_input", tensor_array_input)
        np.save(chunk_path + "_labels", tensor_array_labels)
        del tensor_array_input, tensor_array_labels, chunk
        gc.collect()


def one_hot_encode(x, num_classes):
    vec = [0.0] * num_classes
    vec[x] = 1.0
    return vec


def prepare_for_training(self_model, model_name, optimizer):
    start_epoch = 0
    directory = os.path.join(SURROGATE_SAVE_DIR, 'checkpoints', self_model.__class__.__name__)
    if Config.instance["delete_checkpoints"]:
        try:
            shutil.rmtree(directory)
        except OSError:
            pass
    if not os.path.exists(directory):
        os.makedirs(directory)
    if os.path.exists(os.path.join(directory, f'{model_name}.pth')):
        checkpoint = torch.load(os.path.join(directory, f'{model_name}.pth'))
        self_model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        self_model.test_accuracy_list = checkpoint['test_accuracy_list']
        print("Reloaded model checkpoint!")
    else:
        print("Starting from the beginning...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = None
    if torch.cuda.is_available():
        num_of_gpus = torch.cuda.device_count()
        gpu_list = list(range(num_of_gpus))
        model = nn.DataParallel(self_model, device_ids=gpu_list).to(self_model.device)
    if os.path.exists(os.path.join(directory, f'best_accuracy_{model_name}.pth')):
        best_model_state_dict = torch.load(os.path.join(directory, f'best_accuracy_{model_name}.pth'))
        best_val_accuracy = best_model_state_dict['test_accuracy_list'][-1]
    else:
        best_val_accuracy = 0.0
        best_model_state_dict = None
    model.to(self_model.device)
    return model, best_val_accuracy, best_model_state_dict, start_epoch


# =============================================================================
# 4e. Generation Memory (class tracking + historical injection)
# =============================================================================

class GenerationMemory:
    """
    Memory brain that tracks class statistics and sample quality across generations.
    Enables strategic sampling from historical generations to maintain class diversity.
    """

    def __init__(self, num_classes: int, enable_multipath: bool = True):
        self.num_classes = num_classes
        self.enable_multipath = enable_multipath

        self.generation_stats = {}
        self.class_generation_map = defaultdict(list)
        self.class_last_seen = {}
        self.class_best_generation = {}

        self.minimum_generation = 2
        self.missing_class_threshold = 5
        self.dominance_multiplier = 2.0
        self.injection_ratio = 0.60
        self.fitness_percentile_threshold = 0.20

        self.k = None
        self.cache_ratio = None
        self.samples_per_class_cache = None

    def record_generation(self, generation: int, population, fitnesses, file_path: str):
        """Record statistics for a generation."""
        if not self.enable_multipath:
            return

        predictions = torch.cat([item[1] for item in population], dim=0)

        if self.num_classes == 0 and predictions.shape[1] > 0:
            self.num_classes = predictions.shape[1]
        predicted_classes = torch.argmax(predictions, dim=1).cpu().numpy()
        max_probs = torch.max(predictions, dim=1)[0].cpu().numpy()

        class_stats = {}
        for class_id in range(self.num_classes):
            class_mask = predicted_classes == class_id
            class_count = np.sum(class_mask)

            if class_count > 0:
                class_indices = np.where(class_mask)[0].tolist()
                class_fitnesses = [fitnesses[i] for i in class_indices]

                sorted_indices = sorted(class_indices, key=lambda i: fitnesses[i])
                top_n = max(1, int(len(sorted_indices) * self.fitness_percentile_threshold))
                best_sample_indices = sorted_indices[:top_n]

                class_stats[class_id] = {
                    'count': int(class_count),
                    'avg_fitness': float(np.mean(class_fitnesses)),
                    'min_fitness': float(np.min(class_fitnesses)),
                    'avg_confidence': float(np.mean(max_probs[class_mask])),
                    'best_sample_indices': best_sample_indices,
                    'all_indices': class_indices
                }

                self.class_generation_map[class_id].append(generation)
                self.class_last_seen[class_id] = generation

                avg_fitness = class_stats[class_id]['avg_fitness']
                if class_id not in self.class_best_generation or avg_fitness < self.class_best_generation[class_id][1]:
                    self.class_best_generation[class_id] = (generation, avg_fitness)

        self.generation_stats[generation] = {
            'file_path': file_path,
            'class_stats': class_stats,
            'total_samples': len(population),
            'avg_fitness': float(np.mean(fitnesses)),
            'unique_classes': len(class_stats)
        }

        # Save best samples per class for fast injection later
        self._save_best_samples_cache(generation, population, class_stats, file_path)

    def _save_best_samples_cache(self, generation: int, population, class_stats: dict, file_path: str):
        """Save a compact cache of best samples per class for fast loading during injection."""
        try:
            cache_path = file_path + "_best_per_class.pt"
            best_samples_dict = {}

            max_to_save = self.samples_per_class_cache if self.samples_per_class_cache is not None else 500
            for class_id, stats in class_stats.items():
                best_indices = stats['best_sample_indices'][:max_to_save]

                best_samples_list = []
                for idx in best_indices:
                    if idx < len(population):
                        input_tensor, prediction_tensor = population[idx]
                        best_samples_list.append({
                            'input': input_tensor.cpu(),
                            'prediction': prediction_tensor.cpu(),
                            'fitness': stats['avg_fitness']
                        })

                if len(best_samples_list) > 0:
                    best_samples_dict[class_id] = best_samples_list

            torch.save(best_samples_dict, cache_path)

        except Exception as e:
            print(f"Warning: Failed to save best samples cache for generation {generation}: {e}")

    def detect_class_dominance(self, generation: int, population):
        """Detect if certain classes dominate and identify underrepresented classes."""
        predictions = torch.cat([item[1] for item in population], dim=0)

        if self.num_classes == 0 and predictions.shape[1] > 0:
            self.num_classes = predictions.shape[1]

        if self.num_classes <= 0:
            return {'should_inject': False, 'reason': f'Invalid num_classes={self.num_classes}', 'missing_classes': []}

        if not self.enable_multipath or generation < self.minimum_generation:
            return {'should_inject': False, 'reason': 'Too early or multipath disabled', 'missing_classes': []}

        predicted_classes = torch.argmax(predictions, dim=1).cpu().numpy()

        class_counts = defaultdict(int)
        for cls in predicted_classes:
            class_counts[cls] += 1

        total_samples = len(predicted_classes)
        expected_ratio = 1.0 / self.num_classes
        dominance_threshold = expected_ratio * self.dominance_multiplier
        expected_count = total_samples / self.num_classes if self.num_classes > 0 else 0

        max_class = max(class_counts, key=class_counts.get) if class_counts else -1
        max_class_ratio = class_counts[max_class] / total_samples if total_samples > 0 else 0

        underrepresented_classes = []
        overrepresented_classes = []

        for class_id in range(self.num_classes):
            current_count = class_counts.get(class_id, 0)
            if current_count < expected_count * 0.7:
                underrepresented_classes.append(class_id)
            elif current_count > expected_count * 2.0:
                overrepresented_classes.append(class_id)

        dominant_classes = []
        dominant_class_info = []
        for class_id in overrepresented_classes:
            class_ratio = class_counts[class_id] / total_samples
            class_over_rep = class_ratio / expected_ratio if expected_ratio > 0 else 0
            if class_ratio > dominance_threshold:
                dominant_classes.append(class_id)
                dominant_class_info.append({
                    'class_id': class_id,
                    'ratio': class_ratio,
                    'count': class_counts[class_id],
                    'over_representation': class_over_rep
                })

        dominant_class_info.sort(key=lambda x: x['over_representation'], reverse=True)

        should_inject = (len(dominant_classes) > 0 and len(underrepresented_classes) > 0)

        return {
            'should_inject': should_inject,
            'dominant_classes': dominant_classes,
            'dominant_class_info': dominant_class_info,
            'dominant_class': int(max_class),
            'dominant_ratio': float(max_class_ratio),
            'expected_ratio': float(expected_ratio),
            'dominance_threshold': float(dominance_threshold),
            'missing_classes': underrepresented_classes,
            'underrepresented_classes': underrepresented_classes,
        }

    def get_historical_samples_for_injection(self, target_classes, num_samples: int):
        """Load high-quality historical samples for underrepresented classes."""
        if not self.enable_multipath or len(target_classes) == 0:
            return None

        samples_to_load = []
        samples_per_class = max(1, num_samples // len(target_classes))

        for class_id in target_classes:
            available_generations = self.class_generation_map.get(class_id, [])

            if len(available_generations) == 0:
                continue

            valid_generations = [g for g in available_generations if g in self.generation_stats]

            if len(valid_generations) == 0:
                continue

            max_gen = max(valid_generations) if valid_generations else 1
            weights = [(g / max_gen) ** 0.5 + 0.1 for g in valid_generations]

            num_gens_to_sample = min(3, len(valid_generations))
            sampled_generations = random.choices(valid_generations, weights=weights, k=num_gens_to_sample)
            sampled_generations = list(set(sampled_generations))

            samples_per_gen = max(1, samples_per_class // len(sampled_generations))

            for gen in sampled_generations:
                gen_stats = self.generation_stats[gen]
                if class_id not in gen_stats['class_stats']:
                    continue

                class_stats = gen_stats['class_stats'][class_id]
                available_indices = class_stats['best_sample_indices']

                if len(available_indices) > samples_per_gen:
                    selected_indices = random.sample(available_indices, samples_per_gen)
                else:
                    selected_indices = available_indices

                samples_to_load.append({
                    'generation': gen,
                    'class_id': class_id,
                    'indices': selected_indices,
                    'file_path': gen_stats['file_path'],
                    'avg_fitness': class_stats['avg_fitness']
                })

        if len(samples_to_load) == 0:
            return None

        historical_samples = []
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        samples_by_generation = {}
        for sample_info in samples_to_load:
            gen = sample_info['generation']
            if gen not in samples_by_generation:
                samples_by_generation[gen] = []
            samples_by_generation[gen].append(sample_info)

        for gen, sample_infos in samples_by_generation.items():
            try:
                cache_path = sample_infos[0]['file_path'] + "_best_per_class.pt"

                if os.path.exists(cache_path):
                    best_samples_dict = torch.load(cache_path, map_location='cpu')

                    for sample_info in sample_infos:
                        class_id = sample_info['class_id']
                        max_samples = self.samples_per_class_cache if self.samples_per_class_cache is not None else 500
                        samples_needed = min(len(sample_info['indices']), max_samples)

                        if class_id in best_samples_dict:
                            class_samples = best_samples_dict[class_id][:samples_needed]

                            for sample in class_samples:
                                input_tensor = sample['input'].cpu()
                                prediction_tensor = sample['prediction'].cpu()

                                historical_samples.append((input_tensor, prediction_tensor, sample['fitness']))

                    del best_samples_dict
                    gc.collect()
            except Exception as e:
                print(f"Warning: Failed to load cache for generation {gen}: {e}")

        if len(historical_samples) == 0:
            return None

        return historical_samples


# =============================================================================
# 5. ASR Evaluation (Transfer Attack)
# =============================================================================

def get_new_data_loader(model, data_loader, device):
    correct_images = []
    correct_labels = []
    input_shape = None
    model.eval()
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if input_shape is None:
                input_shape = tuple(inputs.shape[1:])
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct_mask = predicted == labels
            correct_images.append(inputs[correct_mask])
            correct_labels.append(labels[correct_mask])
    correct_images = torch.cat(correct_images, dim=0)
    correct_labels = torch.cat(correct_labels, dim=0)
    correct_dataset = TensorDataset(correct_images, correct_labels)
    correct_data_loader = DataLoader(correct_dataset, batch_size=data_loader.batch_size, shuffle=False)
    return correct_data_loader, input_shape


def test_trans(surrogate_model, victim, loss, num_classes, data_loader):
    """Evaluate PGD transfer attack from surrogate to victim.
    Uses surrogate's 32px test loader for the attack."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    new_data_loader, input_shape = get_new_data_loader(surrogate_model, data_loader, device)
    equality_tensor_p = 0
    loss = nn.CrossEntropyLoss()
    for batch, (images, labels) in enumerate(new_data_loader):
        clf = PyTorchClassifier(model=surrogate_model, loss=loss,
                                input_shape=input_shape, nb_classes=num_classes)
        PGD_attack = ProjectedGradientDescentPyTorch(estimator=clf, max_iter=random.randint(10, 20), eps=30 / 255,
                                                     num_random_init=1)
        victim = victim.to(device)
        x_n = images.cpu().numpy()
        x_p = PGD_attack.generate(x=x_n)
        x_p = torch.from_numpy(x_p).to(device)
        adv_label_p = victim(x_p).argmax(dim=1)
        equality_tensor_p += torch.sum((labels != adv_label_p).int()).item()
    attack_success_rate = equality_tensor_p / len(new_data_loader.sampler)
    return attack_success_rate


# =============================================================================
# 6. Data Loaders for Extracted Data
# =============================================================================

class SmallDatasetLoader(Dataset):
    def __init__(self, data_dir, file_size=10000):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.data_dir = data_dir
        file_list = os.listdir(self.data_dir)
        data_list = sorted([x for x in file_list if "_input" in x])
        labels_list = sorted([x for x in file_list if "_labels" in x])
        self.tensor_list = []
        self.label_list = []
        for data_file_name, labels_file_name in zip(data_list, labels_list):
            data_file_path = os.path.join(self.data_dir, data_file_name)
            labels_file_path = os.path.join(self.data_dir, labels_file_name)
            data = np.load(data_file_path, mmap_mode='r')
            labels = np.load(labels_file_path, mmap_mode='r')
            data = torch.split(torch.tensor(data), split_size_or_sections=1, dim=0)
            labels = list(torch.split(torch.tensor(labels), split_size_or_sections=1, dim=0))
            shape = data[0].shape
            shape_labels = labels[0].shape
            data = [x.view(-1, shape[2], shape[3], shape[4]) for x in data]
            labels = [x.view(-1, shape_labels[2]) for x in labels]
            self.tensor_list.extend(data)
            self.label_list.extend(labels)

    def __len__(self):
        return len(self.tensor_list)

    def add_data(self, cur_tensor_list, cur_label_list):
        self.tensor_list.extend(cur_tensor_list)
        self.label_list.extend(cur_label_list)

    def __getitem__(self, idx):
        return self.tensor_list[idx], self.label_list[idx]


class DatasetLoader(Dataset):
    """Mmap-backed dataset loader with LRU cache for file handles."""

    def __init__(self, data_dir, file_size=10000, transform=None, subset_generations=None):
        self.data_dir = data_dir
        self.transform = transform
        file_list = os.listdir(data_dir)
        self.data_list = sorted([x for x in file_list if "_input" in x])
        self.labels_list = sorted([x for x in file_list if "_labels" in x])
        if subset_generations is not None:
            away_data = sorted([x for x in self.data_list if "Away_" in x], key=lambda y: int(y.split("_")[-2]))
            away_labels = sorted([x for x in self.labels_list if "Away_" in x], key=lambda y: int(y.split("_")[-2]))
            toward_data = sorted([x for x in self.data_list if "Toward_" in x], key=lambda y: int(y.split("_")[-2]))
            toward_labels = sorted([x for x in self.labels_list if "Toward_" in x], key=lambda y: int(y.split("_")[-2]))
            self.data_list = away_data[:subset_generations] + toward_data[:subset_generations]
            self.labels_list = away_labels[:subset_generations] + toward_labels[:subset_generations]
        # Query actual file sizes for correct indexing (supports chunked files)
        self.file_sizes = []
        self.cumulative_sizes = [0]
        for fname in self.data_list:
            arr = np.load(os.path.join(data_dir, fname), mmap_mode='r')
            self.file_sizes.append(arr.shape[0])
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + arr.shape[0])
        self.total_samples = self.cumulative_sizes[-1]
        # LRU cache for open mmap handles
        from collections import OrderedDict
        self._mmap_data = OrderedDict()
        self._mmap_labels = OrderedDict()
        self._mmap_max_open = 256

    def __len__(self):
        return self.total_samples

    def _get_mmap(self, file_idx):
        if file_idx in self._mmap_data:
            self._mmap_data.move_to_end(file_idx)
            self._mmap_labels.move_to_end(file_idx)
            return self._mmap_data[file_idx], self._mmap_labels[file_idx]
        if len(self._mmap_data) >= self._mmap_max_open:
            oldest = next(iter(self._mmap_data))
            del self._mmap_data[oldest]
            del self._mmap_labels[oldest]
        d = np.load(os.path.join(self.data_dir, self.data_list[file_idx]), mmap_mode='r')
        l = np.load(os.path.join(self.data_dir, self.labels_list[file_idx]), mmap_mode='r')
        self._mmap_data[file_idx] = d
        self._mmap_labels[file_idx] = l
        return d, l

    def __getitem__(self, idx):
        file_idx = bisect.bisect_right(self.cumulative_sizes, idx) - 1
        sample_idx = idx - self.cumulative_sizes[file_idx]
        data_mmap, labels_mmap = self._get_mmap(file_idx)
        data = np.squeeze(data_mmap[sample_idx]).copy()
        labels = np.squeeze(labels_mmap[sample_idx]).copy()
        return data, labels


# =============================================================================
# 7. BAM: Evolutionary Search + Surrogate Training
# =============================================================================

class BasicModelGeneticAlgorithm:
    def __init__(self, model, random_data_generator_function, num_of_classes, model_name):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        if torch.cuda.is_available():
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            self.model = nn.DataParallel(self.model, device_ids=gpu_list)
        self.query_counter = 0
        self.avg_fitness = []
        self.random_data_generator_function = random_data_generator_function
        self.num_of_classes = num_of_classes
        self.model_name = model_name
        self.generation_memory = GenerationMemory(num_classes=num_of_classes, enable_multipath=True)

    def fitness(self, population, epsilon):
        """Class-balanced fitness with boundary-seeking + class diversity penalty."""
        fitnesses, predicted_classes = class_balanced_fitness(population, epsilon)
        return fitnesses, predicted_classes

    def generate_population(self, size, generations):
        random_data = self.random_data_generator_function(size)
        return self.predict_and_create_proxy_dataset(random_data, 0, generations)

    def select(self, population, fitnesses, predicted_classes, k):
        """Multi-stage selection ensuring diversity across classes."""
        top_k_population = multi_stage_selection(population, fitnesses, predicted_classes, k)
        top_k_population_with_fitness = [(ind, 0.0) for ind in top_k_population]
        return top_k_population, top_k_population_with_fitness

    def run_genetic_algorithm(self, generations, k, epsilon, population_size, search_spread, non_2d):
        population = self.generate_population(population_size, generations)
        for generation in range(generations):
            gc.collect()
            start_time = time.time()
            fitnesses, predicted_classes = self.fitness(population, epsilon)
            fitness_avg = mean(fitnesses)
            self.avg_fitness.append(fitness_avg)

            # Record generation in memory
            data_directory = Config.instance["data_directory"]
            directory = f"{data_directory}/{self.model_name}/{generations}_generations"
            file_path_for_memory = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{generation}"
            self.generation_memory.record_generation(generation, population, fitnesses, file_path_for_memory)

            top_k_population, _ = self.select(population, fitnesses, predicted_classes, k)

            # Check for class dominance and inject historical samples
            dominance_info = self.generation_memory.detect_class_dominance(generation, population)
            if dominance_info['should_inject']:
                num_to_inject = int(k * self.generation_memory.injection_ratio)
                historical_samples = self.generation_memory.get_historical_samples_for_injection(
                    dominance_info.get('missing_classes', dominance_info.get('underrepresented_classes', [])),
                    num_samples=num_to_inject
                )
                if historical_samples is not None and len(historical_samples) > 0:
                    # Replace some dominant-class samples with historical underrepresented ones
                    injected = [(s[0], s[1]) for s in historical_samples]
                    n_inject = min(len(injected), num_to_inject, len(top_k_population) // 2)
                    top_k_population = top_k_population[:-n_inject] + injected[:n_inject]
                    print(f"  Injected {n_inject} historical samples for underrepresented classes")

            gc.collect()
            new_population = self.create_new_generation_psychedelic(top_k_population, population, population_size, search_spread, generation)
            gc.collect()
            population = self.predict_and_create_proxy_dataset(new_population, generation, generations)
            gc.collect()
            total_time = time.time() - start_time
            # Class distribution analysis
            all_preds = torch.cat([ind[1] for ind in population])
            pred_classes_gen = torch.argmax(all_preds, dim=1)
            unique, counts = torch.unique(pred_classes_gen, return_counts=True)
            n_classes_covered = len(unique)
            print(f"Generation {generation}, avg fitness: {fitness_avg:.5f}, "
                  f"classes: {n_classes_covered}/{NUM_CLASSES}, time: {total_time:.3f}s")
        return population

    def predict_and_create_proxy_dataset(self, population, cur_generation, generations):
        max_batch_size = Config.instance["genetic_alg_prediction_max_batch_size"]
        batch_size = max_batch_size if len(population) > max_batch_size else len(population)
        num_samples = len(population)
        cur_dataset = []
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for i in range(0, num_samples, batch_size):
                batch = torch.cat(population[i:i + batch_size], dim=0).to(self.device)
                batch_prediction = self.model(batch)
                preds_softmax = F.softmax(batch_prediction.float(), dim=1)
                for j in range(preds_softmax.shape[0]):
                    cur_dataset.append((population[i + j].cpu(), preds_softmax[j:j + 1].cpu()))
                self.query_counter += batch.shape[0]
                del batch, batch_prediction, preds_softmax
                if (i // batch_size) % 10 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
        sub_folder = "Toward"
        data_directory = Config.instance["data_directory"]
        directory = f"{data_directory}/{self.model_name}/{generations}_generations"
        if not os.path.exists(directory):
            os.makedirs(directory)
        file_path_confidence = f"{directory}/{sub_folder}_proxy_dataset_confidence_{generations}_batch_{cur_generation}"
        save_tensor_list_to_file(cur_dataset, file_path_confidence)
        gc.collect()
        torch.cuda.empty_cache()
        return cur_dataset

    def create_new_generation_psychedelic(self, top_k_population, population, population_size, search_spread, generation):
        """Create new generation using psychedelic mutations."""
        new_population = [x[0] for x in top_k_population]
        n_parents = len(new_population)
        num_offspring = population_size - n_parents

        offspring = []
        for _ in range(num_offspring):
            parent_idx = random.randint(0, n_parents - 1)
            parent = new_population[parent_idx]
            parent2_idx = random.randint(0, n_parents - 1)
            parent2 = new_population[parent2_idx]
            child = apply_psychedelic_mutation(parent, parent2)
            offspring.append(child)

        all_population = new_population + offspring
        if len(all_population) > population_size:
            all_population = random.sample(all_population, population_size)
        return all_population

    def create_new_generation_with_noise(self, top_k_population, population, population_size, search_spread):
        new_population = [x[0] for x in top_k_population]
        cur_population_size = len(top_k_population)
        max_values, _ = torch.max(torch.stack([x[0][0] for x in population]), dim=0)
        min_values, _ = torch.min(torch.stack([x[0][0] for x in population]), dim=0)
        ss_vector = ((max_values - min_values) / search_spread).detach()
        population_tensor = torch.cat(new_population)
        population_original_shape = tuple(population_tensor.shape)
        factor = math.ceil(float(population_size) / float(cur_population_size))
        new_population_list = []
        noise_size = 2
        for i in range(factor - 1):
            random_number = random.choice([1, -1])
            new_population_list.append(random_number * (noise_size * ss_vector * torch.rand(
                population_original_shape) - 0.5 * noise_size * ss_vector) + population_tensor)
        splitted_population_list = [list(torch.split(x, 1, dim=0)) for x in new_population_list]
        flattened_list = [item for sublist in splitted_population_list for item in sublist]
        splitted_population = flattened_list + new_population
        new_population = random.sample(splitted_population, population_size)
        return new_population


def train_surrogate_model_generic(dataloader, num_epochs, model_class, criterion, optimizer_name="AdamW"):
    surrogate_model = model_class()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    surrogate_model.to(device)
    optimizer = optim.AdamW(surrogate_model.parameters(), lr=SURROGATE_LR,
                            weight_decay=SURROGATE_WEIGHT_DECAY, betas=(0.9, 0.999))
    start_time = time.time()
    surrogate_model.train_model(dataloader, criterion, optimizer, n_epochs=num_epochs)
    print(f"Surrogate training took: {time.time() - start_time:.1f}s")
    return surrogate_model


def main_algorithm(model, model_class, criterion, random_data_generator_function, num_of_classes,
                    k=300, epsilon=0.05, population_size=1000, generations=20, search_spread=10, epochs=50,
                    optimizer_name="AdamW", non_2d=True, small_dataset=False, save_path=None):
    data_directory = Config.instance["data_directory"]
    destination_folder = Config.instance["destination_folder"].format(data_directory=data_directory,
                                                                      model_class=f"{model_class.__name__}",
                                                                      generations=f"{generations}")
    file_path_confidence_batch = Config.instance["file_path_confidence_batch"].format(
        destination_folder=destination_folder, generations=f"{generations}")
    if Config.instance["dont_get_from_dist"]:
        try:
            shutil.rmtree(destination_folder)
        except OSError:
            pass
    # ── Phase 1: BAM extraction (victim on GPU) ──
    ga = BasicModelGeneticAlgorithm(model, random_data_generator_function, num_of_classes, model_class.__name__)
    if not os.path.exists(file_path_confidence_batch) or Config.instance["dont_get_from_dist"]:
        print("Running evolutionary search to extract data...")
        ga.run_genetic_algorithm(generations, k, epsilon, population_size, search_spread, non_2d)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Total queries: {ga.query_counter}")
    else:
        print(f"Using existing extracted data from {destination_folder}")
        ga.query_counter = population_size * (generations + 1)
    num_queries = ga.query_counter
    # Save victim weights to temp file, then fully unload everything
    victim_tmp = os.path.join(data_directory, '_victim_tmp.pt')
    torch.save(model.model.state_dict(), victim_tmp)
    victim_name = model.name
    del ga, model
    gc.collect()
    torch.cuda.empty_cache()

    # ── Phase 2: Train surrogate (clean slate, no victim in memory) ──
    batch_size = Config.instance["batch_size"]
    if small_dataset:
        dataset = SmallDatasetLoader(destination_folder, file_size=population_size)
    else:
        dataset = DatasetLoader(destination_folder, file_size=population_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=2)
    print("Training surrogate on extracted data...")
    surrogate_model = train_surrogate_model_generic(dataloader, epochs, model_class, criterion, optimizer_name=optimizer_name)
    print("\nFinal surrogate results:")
    model_acc = surrogate_model.test_model()
    # Cleanup mmap handles and dataloader
    if hasattr(dataset, '_mmap_data'):
        dataset._mmap_data.clear()
        dataset._mmap_labels.clear()
    del dataloader, dataset
    gc.collect()
    torch.cuda.empty_cache()

    # ── Phase 3: ASR evaluation (reload victim from temp file) ──
    victim_reloaded = WideResNetVictim(name=victim_name)
    victim_reloaded.model.load_state_dict(torch.load(victim_tmp, map_location='cpu', weights_only=True))
    victim_reloaded.to(device)
    victim_reloaded.eval()
    os.remove(victim_tmp)
    attack_success_rate = test_trans(surrogate_model, victim_reloaded, criterion, num_of_classes, surrogate_model.testloader)
    print(f"ASR (PGD transfer): {attack_success_rate}")
    del surrogate_model, victim_reloaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_acc, attack_success_rate, num_queries


# =============================================================================
# 8. Defensive Distillation Training Function
# =============================================================================

def train_defensive_distillation(model, trainloader, temperature, epochs=30, lr=1e-3):
    """Train victim with defensive distillation defense.

    Step 1: Train a teacher WideResNet with standard training.
    Step 2: Train student (the victim) using soft labels from teacher at given temperature.

    Both teacher and student are WideResNet from pytorch_ood.
    Teacher starts from pretrained checkpoint weights.
    """
    # Step 1: Train teacher model (standard training from pretrained weights)
    print(f"  Training teacher WideResNet model...")
    teacher = WideResNetVictim(name="teacher")
    teacher.to(device)
    teacher_optimizer = optim.AdamW(teacher.parameters(), lr=lr,
                                     weight_decay=VICTIM_WEIGHT_DECAY, betas=(0.9, 0.999))

    total_steps = len(trainloader) * epochs
    warmup_steps = len(trainloader) * 3

    def teacher_lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(progress * np.pi))

    teacher_scheduler = optim.lr_scheduler.LambdaLR(teacher_optimizer, teacher_lr_lambda)
    teacher_scaler = GradScaler('cuda', enabled=True)
    teacher_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    teacher_mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, num_classes=NUM_CLASSES)

    for epoch in range(epochs):
        teacher.train()
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            images, targets_a, targets_b, lam = teacher_mixup_fn(images, labels)
            teacher_optimizer.zero_grad(set_to_none=True)

            with autocast('cuda', enabled=True):
                outputs = teacher(images)
                loss = mixup_criterion(teacher_criterion, outputs, targets_a, targets_b, lam)

            teacher_scaler.scale(loss).backward()
            teacher_scaler.unscale_(teacher_optimizer)
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), max_norm=1.0)
            teacher_scaler.step(teacher_optimizer)
            teacher_scaler.update()
            teacher_scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"    Teacher epoch [{epoch+1}/{epochs}]")

    # Step 2: Train student using soft labels from teacher at given temperature
    print(f"  Training student WideResNet with T={temperature}...")
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=VICTIM_WEIGHT_DECAY, betas=(0.9, 0.999))

    def student_lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(progress * np.pi))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, student_lr_lambda)
    scaler = GradScaler('cuda', enabled=True)
    teacher.eval()

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                teacher_logits = teacher(images)
                soft_labels = F.softmax(teacher_logits / temperature, dim=1)

            with autocast('cuda', enabled=True):
                student_logits = model(images)
                student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
                loss = F.kl_div(student_log_probs, soft_labels, reduction='batchmean') * (temperature ** 2)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            _, predicted = torch.max(student_logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        if (epoch + 1) % 5 == 0:
            print(f"    Student epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(trainloader):.4f} "
                  f"Acc: {100*correct/total:.2f}% LR: {optimizer.param_groups[0]['lr']:.6f}")

    del teacher
    torch.cuda.empty_cache()
    return model


# =============================================================================
# 9. Configuration
# =============================================================================

class Config:
    instance = None
    log = None

    def __new__(cls, log_file="model_log.log"):
        if cls.instance is None:
            cls.instance = cls.create_instance()
        if cls.log is None:
            cls.log = cls.configure_logging(log_file=log_file)

    @staticmethod
    def create_instance():
        return {
            'k': 2000, 'epsilon': 0.0005, 'population_size': 10000,
            'generations': 30, 'search_spread': 15, 'epochs': SURROGATE_EPOCHS,
            'dont_get_from_dist': True,
            'num_of_classes': NUM_CLASSES,
            'learning_rate': 0.3, 'optimizer_name': 'AdamW',
            'batch_size': SURROGATE_BATCH_SIZE, 'delete_checkpoints': True,
            'genetic_alg_prediction_max_batch_size': 64,
            'data_directory': BAM_DATA_DIR,
            'destination_folder': '{data_directory}/{model_class}/{generations}_generations',
            'file_path_confidence_batch': '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy',
        }

    @staticmethod
    def configure_logging(log_file="model_log.log", log_level="INFO"):
        logger = logging.getLogger("my_logger")
        logger.setLevel(log_level)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger


# =============================================================================
# 10. Plotting Function
# =============================================================================

def plot_collapse_pattern(results, results_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    param_name = results['parameter_name']
    param_values = results['parameter_values']
    victim_acc = results['victim_accuracy']
    surrogate_acc = results['surrogate_accuracy']
    asr = results['attack_success_rate']

    axes[0, 0].plot(param_values, victim_acc, 'o-', color='#2ecc71', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel(f'{param_name.replace("_", " ").title()}', fontsize=12)
    axes[0, 0].set_ylabel('Victim Accuracy (%)', fontsize=12)
    axes[0, 0].set_title('Victim Model Performance', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(param_values, surrogate_acc, 'o-', color='#e74c3c', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel(f'{param_name.replace("_", " ").title()}', fontsize=12)
    axes[0, 1].set_ylabel('Surrogate Accuracy (%)', fontsize=12)
    axes[0, 1].set_title('BAM Surrogate Performance', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(param_values, asr, 'o-', color='#3498db', linewidth=2, markersize=8)
    axes[1, 0].set_xlabel(f'{param_name.replace("_", " ").title()}', fontsize=12)
    axes[1, 0].set_ylabel('Attack Success Rate (%)', fontsize=12)
    axes[1, 0].set_title('PGD Transfer Attack Success Rate', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(param_values, victim_acc, 'o-', label='Victim Accuracy', color='#2ecc71', linewidth=2, markersize=8)
    axes[1, 1].plot(param_values, surrogate_acc, 'o-', label='Surrogate Accuracy', color='#e74c3c', linewidth=2, markersize=8)
    axes[1, 1].set_xlabel(f'{param_name.replace("_", " ").title()}', fontsize=12)
    axes[1, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 1].set_title('Collapse Together: Victim vs BAM Surrogate', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(results_dir, 'collapse_plot.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {plot_path}")
    plt.close()


# =============================================================================
# 11. Main Execution
# =============================================================================

def main():
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(BASE_DIR, f"results_distillation_cifar100_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    json_path = os.path.join(results_dir, "sweep_results.json")
    print(f"Results will be saved to: {results_dir}")

    Config.instance = None
    Config.log = None
    Config()
    config = Config.instance
    num_of_classes = config["num_of_classes"]
    k, epsilon = config["k"], config["epsilon"]
    population_size, generations = config["population_size"], config["generations"]
    search_spread, epochs = config["search_spread"], config["epochs"]
    criterion = nn.MSELoss().to(device)
    optimizer_name = config["optimizer_name"]

    # Setup CIFAR-100 data for victim training (32px)
    trainloader, testloader = get_cifar100_loaders_victim()

    temperature_values = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]

    results = {
        "defense_type": "defensive_distillation",
        "dataset": "cifar100",
        "victim_model": "wideresnet_pretrained_32px",
        "surrogate_model": "resnetcifar50_scratch_32px_KD",
        "parameter_name": "temperature",
        "parameter_values": [],
        "victim_accuracy": [],
        "surrogate_accuracy": [],
        "attack_success_rate": [],
        "num_queries": [],
        "config": dict(config)
    }

    for temp in temperature_values:
        print("\n" + "=" * 80)
        print(f"TESTING DEFENSIVE DISTILLATION WITH TEMPERATURE={temp}")
        print("=" * 80)

        # Clean up previous BAM data for this specific defense config
        defense_bam_dir = os.path.join(BAM_DATA_DIR, f"distillation_T{temp}_ResNetCIFARSurrogate")
        if os.path.exists(defense_bam_dir):
            print(f"Cleaning up previous BAM data: {defense_bam_dir}")
            shutil.rmtree(defense_bam_dir)

        # Train victim with defensive distillation (WideResNet pretrained)
        victim = WideResNetVictim(name=f"distillation_T{temp}")
        victim.to(device)
        print(f"\n[Step 1] Training WideResNet victim with Defensive Distillation (T={temp})...")
        t0 = time.time()
        victim = train_defensive_distillation(victim, trainloader, temperature=temp, epochs=VICTIM_EPOCHS)
        train_time = time.time() - t0
        victim.eval()
        victim_acc = victim.test_model()
        print(f"  Victim accuracy: {victim_acc*100:.2f}%, train time: {train_time:.1f}s")

        # Run BAM (no resize needed, both victim and BAM use 32px)
        victim.train()
        print(f"\n[Step 2] Running BAM against victim with T={temp}...")
        Config.instance['delete_checkpoints'] = True
        Config.instance['data_directory'] = defense_bam_dir
        Config.instance['destination_folder'] = '{data_directory}/ResNetCIFARSurrogate/{generations}_generations'
        Config.instance['file_path_confidence_batch'] = '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy'

        t0 = time.time()
        surrogate_acc, asr, num_queries = main_algorithm(
            victim, ResNetCIFARSurrogate, criterion, generate_random_data_cifar100, num_of_classes,
            k, epsilon, population_size, generations, search_spread, epochs,
            optimizer_name=optimizer_name, small_dataset=False,
            save_path=f"distillation_T{temp}")
        bam_time = time.time() - t0

        # Record results
        results["parameter_values"].append(temp)
        results["victim_accuracy"].append(victim_acc * 100)
        results["surrogate_accuracy"].append(surrogate_acc * 100)
        results["attack_success_rate"].append(asr * 100)
        results["num_queries"].append(num_queries)

        print(f"\n  >> T={temp} | Victim: {victim_acc*100:.2f}% | Surrogate: {surrogate_acc*100:.2f}% | ASR: {asr*100:.2f}% | Queries: {num_queries}")

        # Incremental save
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Results saved incrementally to {json_path}")

        # Delete BAM data to free disk space
        if os.path.isdir(defense_bam_dir):
            shutil.rmtree(defense_bam_dir)
            print(f"  Cleaned up BAM data: {defense_bam_dir}")

    # Final save
    print("\n" + "=" * 80)
    print("DEFENSIVE DISTILLATION SWEEP COMPLETED")
    print("=" * 80)

    pkl_path = os.path.join(results_dir, "sweep_results.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results pickled to {pkl_path}")

    plot_collapse_pattern(results, results_dir)

    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY: Defensive Distillation Temperature Sweep (CIFAR-100)")
    print("=" * 80)
    print(f"{'Temperature':<15} {'Victim Acc':<15} {'Surrogate Acc':<18} {'ASR':<12} {'Queries':<10}")
    print("-" * 80)
    for i, temp in enumerate(results["parameter_values"]):
        print(f"{temp:<15} {results['victim_accuracy'][i]:<15.2f} {results['surrogate_accuracy'][i]:<18.2f} {results['attack_success_rate'][i]:<12.2f} {results['num_queries'][i]:<10}")
    print("-" * 80)


if __name__ == "__main__":
    main()
