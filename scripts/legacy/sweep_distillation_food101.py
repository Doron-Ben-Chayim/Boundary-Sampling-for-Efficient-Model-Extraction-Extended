#!/usr/bin/env python3
"""
Defensive Distillation Parameter Sweep for BAM Robustness — Food-101 (10 Classes)

Sweeps through multiple temperature values to show that BAM extraction and victim model
performance collapse together as defense strength increases.

Uses Food-101 10-class subset with:
  - Victim:    ConvNeXt-Base (pretrained=True, 512px) — same as train_food101_10_classes.ipynb
  - Surrogate: ResNet50 (pretrained=False, 224px, KD) — same as train_food10_surrogate_resnet50.py

Temperature values: [1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
"""

import argparse
import bisect
import gc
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
# import seaborn as sns  # unused; breaks on blackwell-sm120 (numpy/pandas mismatch)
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
from torchvision import datasets, transforms, models
import torchvision.transforms.functional as TF

import timm
import config as repo_config  # repo-root paths (renamed to avoid collision with BAM Config.instance)
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Path constants ──
FOOD101_ROOT = str(repo_config.DATA_ROOT)
FOOD101_10_IMAGES = str(repo_config.FOOD101_10_DIR)
BAM_DATA_DIR = str(repo_config.GENERATIONS_ROOT / 'model_extraction_food101')
BASE_DIR = str(repo_config.RESULTS_ROOT / 'gradient_obfuscation')
VICTIM_SAVE_DIR = os.path.join(BASE_DIR, 'saved_victims_food101')
SURROGATE_SAVE_DIR = os.path.join(BASE_DIR, 'saved_surrogates_food101')

for d in [BAM_DATA_DIR, VICTIM_SAVE_DIR, SURROGATE_SAVE_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Dataset constants ──
VICTIM_IMAGE_SIZE = 512   # ConvNeXt-Base uses 512px
SURROGATE_IMAGE_SIZE = 224  # ResNet50 surrogate uses 224px
BAM_IMAGE_SIZE = 224  # BAM generates 224px images
NUM_CLASSES = 10
SELECTED_CLASSES = [
    'donuts', 'french_fries', 'hamburger', 'hot_dog', 'ice_cream',
    'pancakes', 'pizza', 'sushi', 'tacos', 'waffles',
]

# Mapping from SELECTED_CLASSES names to actual directory names in food_101_10
CLASS_TO_DIR = {
    'donuts': 'doughnut',
    'french_fries': 'french_fries',
    'hamburger': 'hamburger',
    'hot_dog': 'hot_dog',
    'ice_cream': 'ice_cream',
    'pancakes': 'pancake',
    'pizza': 'pizza',
    'sushi': 'sushi',
    'tacos': 'taco',
    'waffles': 'waffle',
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGENET_MEAN_T = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
IMAGENET_STD_T = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

# Class balance weight for fitness function
CLASS_BALANCE_WEIGHT = 15.0

# ── Victim training config (from notebook) ──
VICTIM_EPOCHS = 50
VICTIM_BATCH_SIZE = 32
VICTIM_LR = 1e-3
VICTIM_WEIGHT_DECAY = 0.05
VICTIM_MIXUP_ALPHA = 0.2
VICTIM_CUTMIX_ALPHA = 1.0

# ── Surrogate training config (from train_food10_surrogate_resnet50.py) ──
SURROGATE_EPOCHS = 50
SURROGATE_BATCH_SIZE = 128
SURROGATE_LR = 3e-4
SURROGATE_WEIGHT_DECAY = 3e-4
SURROGATE_WARMUP_EPOCHS = 3
SURROGATE_TEMPERATURE = 3.0
SURROGATE_MIXUP_ALPHA = 0.2
SURROGATE_LABEL_SMOOTHING = 0.1
SURROGATE_DROPOUT = 0.3
EARLY_STOP_PATIENCE = 10


# =============================================================================
# 1. Food-101 10-Class Dataset
# =============================================================================

class Food101Subset(Dataset):
    """Food-101 dataset filtered to only include selected classes (using metadata JSON)."""

    def __init__(self, data_dir, split, selected_classes, transform=None):
        self.data_dir = Path(data_dir) / 'food-101'
        self.images_dir = self.data_dir / 'images'
        self.transform = transform

        meta_file = self.data_dir / 'meta' / f'{split}.json'
        with open(meta_file, 'r') as f:
            meta = json.load(f)

        self.selected_classes = sorted(selected_classes)
        self.class_to_idx = {cls: i for i, cls in enumerate(self.selected_classes)}

        self.samples = []
        for cls in self.selected_classes:
            if cls in meta:
                for img_name in meta[cls]:
                    img_path = self.images_dir / f'{img_name}.jpg'
                    label = self.class_to_idx[cls]
                    self.samples.append((img_path, label))

        self.classes = self.selected_classes
        print(f"Loaded {len(self.samples)} samples for {len(self.selected_classes)} classes ({split})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def get_victim_transforms():
    """Get transforms matching the victim notebook (512px ConvNeXt-Base)."""
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(VICTIM_IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.25),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(int(VICTIM_IMAGE_SIZE * 1.14)),
        transforms.CenterCrop(VICTIM_IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return transform_train, transform_test


def get_surrogate_test_transforms():
    """Get test transforms for surrogate evaluation (224px)."""
    return transforms.Compose([
        transforms.Resize(int(SURROGATE_IMAGE_SIZE * 1.14)),
        transforms.CenterCrop(SURROGATE_IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_food101_loaders_victim():
    """Create train and test data loaders for victim training (512px)."""
    transform_train, transform_test = get_victim_transforms()

    trainset = Food101Subset(
        data_dir=FOOD101_ROOT, split='train',
        selected_classes=SELECTED_CLASSES, transform=transform_train
    )
    testset = Food101Subset(
        data_dir=FOOD101_ROOT, split='test',
        selected_classes=SELECTED_CLASSES, transform=transform_test
    )

    trainloader = DataLoader(trainset, batch_size=VICTIM_BATCH_SIZE, shuffle=True,
                             num_workers=4, pin_memory=True, drop_last=True)
    testloader = DataLoader(testset, batch_size=VICTIM_BATCH_SIZE * 2, shuffle=False,
                            num_workers=4, pin_memory=True)

    return trainloader, testloader


# =============================================================================
# 2. Mixup / CutMix (from notebook)
# =============================================================================

class Mixup:
    """Mixup and CutMix augmentation (from victim notebook)."""

    def __init__(self, mixup_alpha=0.2, cutmix_alpha=1.0, num_classes=10):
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

class ConvNeXtVictim(nn.Module):
    """ConvNeXt-Base victim model (pretrained, 512px) — matching the notebook."""

    def __init__(self, name="victim_model", num_classes=NUM_CLASSES):
        super(ConvNeXtVictim, self).__init__()
        self.name = name
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_accuracy_list = []

        # Create model (same as notebook)
        self.model = timm.create_model(
            'convnext_base',
            pretrained=True,
            num_classes=num_classes,
            drop_path_rate=0.2,
        )

        # Create test loader (512px)
        _, transform_test = get_victim_transforms()
        testset = Food101Subset(
            data_dir=FOOD101_ROOT, split='test',
            selected_classes=SELECTED_CLASSES, transform=transform_test
        )
        self.testloader = DataLoader(testset, batch_size=VICTIM_BATCH_SIZE * 2,
                                     shuffle=False, num_workers=4, pin_memory=True)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(self.device)
        # If input is 224px (from BAM), resize to 512px for victim
        if x.shape[-1] != VICTIM_IMAGE_SIZE or x.shape[-2] != VICTIM_IMAGE_SIZE:
            x = F.interpolate(x, size=(VICTIM_IMAGE_SIZE, VICTIM_IMAGE_SIZE),
                              mode='bilinear', align_corners=False)
        return self.model(x)

    def test_model(self):
        correct = 0
        total = 0
        self.eval()
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)  # Already 512px from testloader
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"The accuracy of the victim model f is: {100 * acc:.2f}%")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc


class ResNet50Surrogate(nn.Module):
    """ResNet50 surrogate model (pretrained=False, 224px, KD) — matching train_food10_surrogate_resnet50.py."""

    def __init__(self, num_classes=NUM_CLASSES):
        super(ResNet50Surrogate, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_accuracy_list = []

        # Create model (same as surrogate script)
        self.model = timm.create_model(
            'resnet50',
            pretrained=False,
            num_classes=num_classes,
            drop_rate=SURROGATE_DROPOUT,
        )

        # Create test loader (224px)
        transform_test = get_surrogate_test_transforms()
        testset = Food101Subset(
            data_dir=FOOD101_ROOT, split='test',
            selected_classes=SELECTED_CLASSES, transform=transform_test
        )
        self.testloader = DataLoader(testset, batch_size=SURROGATE_BATCH_SIZE,
                                     shuffle=False, num_workers=4, pin_memory=True)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(self.device)
        # Resize to 224px if needed
        if x.shape[-1] != SURROGATE_IMAGE_SIZE or x.shape[-2] != SURROGATE_IMAGE_SIZE:
            x = F.interpolate(x, size=(SURROGATE_IMAGE_SIZE, SURROGATE_IMAGE_SIZE),
                              mode='bilinear', align_corners=False)
        return self.model(x)

    def train_model(self, train_loader, criterion, optimizer, n_epochs=10, print_every=500,
                    model_name="ResNet50_surrogate_model"):
        """Train surrogate with KD from soft labels (matching surrogate script)."""
        model, best_val_accuracy, best_model_state_dict, start_epoch = prepare_for_training(self, model_name, optimizer)

        # Setup KD training components (from surrogate script)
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

        # Augmentation for extracted data
        augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomResizedCrop(SURROGATE_IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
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

                # Resize to 224px if needed
                if inputs.shape[-1] != SURROGATE_IMAGE_SIZE or inputs.shape[-2] != SURROGATE_IMAGE_SIZE:
                    inputs = F.interpolate(inputs, size=(SURROGATE_IMAGE_SIZE, SURROGATE_IMAGE_SIZE),
                                           mode='bilinear', align_corners=False)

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

                    # Knowledge Distillation loss (from surrogate script)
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


def load_real_food101_images():
    """Load all real image paths from the food_101_10 directory."""
    all_paths = []
    for cls_name, dir_name in CLASS_TO_DIR.items():
        cls_dir = os.path.join(FOOD101_10_IMAGES, dir_name)
        if os.path.isdir(cls_dir):
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    all_paths.append(os.path.join(cls_dir, fname))
    random.shuffle(all_paths)
    print(f"Loaded {len(all_paths)} real image paths from {FOOD101_10_IMAGES}")
    return all_paths


# Pre-load real image paths at module level
_REAL_IMAGE_PATHS = None

def _get_real_image_paths():
    global _REAL_IMAGE_PATHS
    if _REAL_IMAGE_PATHS is None:
        _REAL_IMAGE_PATHS = load_real_food101_images()
    return _REAL_IMAGE_PATHS


def load_single_real_image():
    """Load a random real food image as a normalized tensor (224px for BAM)."""
    paths = _get_real_image_paths()
    path = random.choice(paths)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(BAM_IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    img = Image.open(path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)  # (1, 3, 224, 224)
    return img_tensor


def generate_random_data_food101(num_images):
    """Generate 224px images using 100% real food images for initial seeding."""
    data = []
    for _ in range(num_images):
        try:
            img = load_single_real_image()
        except Exception:
            img = torch.rand(1, 3, BAM_IMAGE_SIZE, BAM_IMAGE_SIZE)
        data.append(img.cpu())
    return data


# =============================================================================
# 4b. Normalization Helpers (for psychedelic mutations)
# =============================================================================

def normalize_for_model(img):
    """Normalize [0,1] image to ImageNet normalization."""
    img = torch.clamp(img, 0, 1)
    return (img - IMAGENET_MEAN_T.to(img.device)) / IMAGENET_STD_T.to(img.device)


def denormalize_from_model(img):
    """Denormalize ImageNet-normalized image back to [0,1]."""
    denorm = img * IMAGENET_STD_T.to(img.device) + IMAGENET_MEAN_T.to(img.device)
    return torch.clamp(denorm, 0, 1)


# =============================================================================
# 4c. Psychedelic Mutation Functions (from bam_ablation_study.py)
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
    mask_smooth = gaussian_filter(mask_np, sigma=10)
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
# 4d. Class-Balanced Fitness & Multi-Stage Selection (from bam_ablation_study.py)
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
    """Multi-stage selection ensuring diversity across classes.

    Stage 1: Guarantee min_per_class samples from each class (best fitness per class).
    Stage 2: Fill remaining slots with overall best fitness samples.
    """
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
    Uses surrogate's 224px test loader for the attack."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Use surrogate's test loader (224px) for the attack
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
        # Victim will auto-resize 224px -> 512px in forward()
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
            top_k_population, _ = self.select(population, fitnesses, predicted_classes, k)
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
    # Use surrogate training config (matching surrogate script)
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
    victim_reloaded = ConvNeXtVictim(name=victim_name)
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

def train_defensive_distillation(model, trainloader, temperature, epochs=50, lr=1e-3):
    """Train victim with defensive distillation defense.

    Step 1: Train a teacher ConvNeXt-Base with standard training (same as notebook).
    Step 2: Train student (the victim) using soft labels from teacher at given temperature.

    Both teacher and student use the notebook's training setup (AdamW, cosine warmup, AMP, Mixup/CutMix).
    """
    # Step 1: Train teacher model (standard training, same as notebook)
    print(f"  Training teacher ConvNeXt-Base model...")
    teacher = ConvNeXtVictim(name="teacher")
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
    teacher_mixup_fn = Mixup(mixup_alpha=VICTIM_MIXUP_ALPHA, cutmix_alpha=VICTIM_CUTMIX_ALPHA)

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
    print(f"  Training student ConvNeXt-Base with T={temperature}...")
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
    results_dir = os.path.join(BASE_DIR, f"results_distillation_food101_{timestamp}")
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

    # Setup Food-101 data for victim training (512px)
    trainloader, testloader = get_food101_loaders_victim()

    temperature_values = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]

    results = {
        "defense_type": "defensive_distillation",
        "dataset": "food101_10class",
        "victim_model": "convnext_base_pretrained_512px",
        "surrogate_model": "resnet50_scratch_224px_KD",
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
        defense_bam_dir = os.path.join(BAM_DATA_DIR, f"distillation_T{temp}_ResNet50Surrogate")
        if os.path.exists(defense_bam_dir):
            print(f"Cleaning up previous BAM data: {defense_bam_dir}")
            shutil.rmtree(defense_bam_dir)

        # Train victim with defensive distillation (ConvNeXt-Base pretrained)
        victim = ConvNeXtVictim(name=f"distillation_T{temp}")
        victim.to(device)
        print(f"\n[Step 1] Training ConvNeXt-Base victim with Defensive Distillation (T={temp})...")
        t0 = time.time()
        victim = train_defensive_distillation(victim, trainloader, temperature=temp, epochs=VICTIM_EPOCHS)
        train_time = time.time() - t0
        victim.eval()
        victim_acc = victim.test_model()
        print(f"  Victim accuracy: {victim_acc*100:.2f}%, train time: {train_time:.1f}s")

        # Run BAM (victim handles 224px->512px resize in forward())
        victim.train()
        print(f"\n[Step 2] Running BAM against victim with T={temp}...")
        Config.instance['delete_checkpoints'] = True
        Config.instance['data_directory'] = defense_bam_dir
        Config.instance['destination_folder'] = '{data_directory}/ResNet50Surrogate/{generations}_generations'
        Config.instance['file_path_confidence_batch'] = '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy'

        t0 = time.time()
        surrogate_acc, asr, num_queries = main_algorithm(
            victim, ResNet50Surrogate, criterion, generate_random_data_food101, num_of_classes,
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
    print("SUMMARY: Defensive Distillation Temperature Sweep (Food-101 10-Class)")
    print("=" * 80)
    print(f"{'Temperature':<15} {'Victim Acc':<15} {'Surrogate Acc':<18} {'ASR':<12} {'Queries':<10}")
    print("-" * 80)
    for i, temp in enumerate(results["parameter_values"]):
        print(f"{temp:<15} {results['victim_accuracy'][i]:<15.2f} {results['surrogate_accuracy'][i]:<18.2f} {results['attack_success_rate'][i]:<12.2f} {results['num_queries'][i]:<10}")
    print("-" * 80)


if __name__ == "__main__":
    main()
