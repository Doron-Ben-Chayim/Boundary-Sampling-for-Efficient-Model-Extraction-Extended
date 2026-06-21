#!/usr/bin/env python3
"""
BAM Hyperparameter Sensitivity: Population Size (N) Sweep — CIFAR-100

Sweeps population_size N ∈ {2000, 5000, 10000, 15000, 20000} on CIFAR-100
with all other BAM parameters fixed. Uses enhanced BAM (class-balanced fitness,
psychedelic mutations, generation memory) with WideResNet victim and ResNet50
surrogate to match existing CIFAR-100 experimental setup.

Usage:
    python hyperparameter_sweep_population_size_cifar100.py
"""

import bisect
import gc
import glob
import json
import math
import os
import random
import shutil
import sys
import time
import warnings
from collections import OrderedDict, defaultdict
from statistics import mean

import matplotlib
import config as repo_config  # repo-root paths (renamed to avoid collision with BAM Config.instance)
matplotlib.use('Agg')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from art.attacks.evasion import ProjectedGradientDescentPyTorch
from art.estimators.classification import PyTorchClassifier
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms
import torchvision.transforms.functional as TF
from pytorch_ood.model import WideResNet

warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =============================================================================
# Constants
# =============================================================================

BASE_DIR = str(repo_config.RESULTS_ROOT / 'gradient_obfuscation')
NUM_CLASSES = 100
IMAGE_SIZE = 32
CIFAR_MEAN = [0.5071, 0.4867, 0.4408]
CIFAR_STD  = [0.2675, 0.2565, 0.2761]
BAM_DATA_DIR = str(repo_config.GENERATIONS_ROOT / 'model_extraction_cifar100_pop_sweep')
SURROGATE_SAVE_DIR = os.path.join(BASE_DIR, 'saved_surrogates_pop_sweep_cifar100')
DATA_ROOT = str(repo_config.CIFAR100_DIR)
VICTIM_CHECKPOINT = str(repo_config.CHECKPOINTS_ROOT / 'cifar100' / 'wideresnet_cifar100.pth')
IMAGENET_SAMPLED_DIR = str(repo_config.IMAGENET_DIR)

# Fixed BAM parameters
BAM_K_RATIO = 0.2         # k = 20% of N (more aggressive for 100 classes)
BAM_GENERATIONS = 30
BAM_EPSILON = 0.0005
BAM_SPREAD = 15
SURROGATE_EPOCHS = 50
SURROGATE_BATCH_SIZE = 256
SURROGATE_LR = 3e-4
SURROGATE_WEIGHT_DECAY = 3e-4
SURROGATE_DROPOUT = 0.3
CLASS_BALANCE_WEIGHT = 15.0

# Sweep values
POPULATION_VALUES = [2000, 5000, 10000, 15000, 20000]

CIFAR_MEAN_T = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
CIFAR_STD_T  = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)

for d in [BAM_DATA_DIR, SURROGATE_SAVE_DIR]:
    os.makedirs(d, exist_ok=True)

print("Running BAM hyperparameter sweep: population size (N) on CIFAR-100")

# =============================================================================
# Config Singleton
# =============================================================================

class Config:
    instance = None

    @classmethod
    def init(cls, population_size, k):
        cls.instance = {
            'k': k,
            'epsilon': BAM_EPSILON,
            'population_size': population_size,
            'generations': BAM_GENERATIONS,
            'search_spread': BAM_SPREAD,
            'epochs': SURROGATE_EPOCHS,
            'dont_get_from_dist': True,
            'num_of_classes': NUM_CLASSES,
            'optimizer_name': 'AdamW',
            'batch_size': SURROGATE_BATCH_SIZE,
            'delete_checkpoints': True,
            'genetic_alg_prediction_max_batch_size': 64,
            'data_directory': BAM_DATA_DIR,
            'destination_folder': '{data_directory}/{model_class}/{generations}_generations',
            'file_path_confidence_batch': '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy',
        }

Config.init(POPULATION_VALUES[-1], int(POPULATION_VALUES[-1] * BAM_K_RATIO))

# =============================================================================
# Normalization
# =============================================================================

def normalize_for_model(img):
    img = torch.clamp(img, 0, 1)
    return (img - CIFAR_MEAN_T.to(img.device)) / CIFAR_STD_T.to(img.device)

def denormalize_from_model(img):
    denorm = img * CIFAR_STD_T.to(img.device) + CIFAR_MEAN_T.to(img.device)
    return torch.clamp(denorm, 0, 1)

# =============================================================================
# Psychedelic Mutation Functions
# =============================================================================

def bilinear_sample(image, x_coords, y_coords):
    h, w = image.shape
    x0 = torch.floor(x_coords).long()
    x1 = x0 + 1
    y0 = torch.floor(y_coords).long()
    y1 = y0 + 1
    x0 = torch.clamp(x0, 0, w - 1); x1 = torch.clamp(x1, 0, w - 1)
    y0 = torch.clamp(y0, 0, h - 1); y1 = torch.clamp(y1, 0, h - 1)
    wx = x_coords - x0.float(); wy = y_coords - y0.float()
    return (image[y0, x0] * (1 - wx) * (1 - wy) +
            image[y0, x1] * wx * (1 - wy) +
            image[y1, x0] * (1 - wx) * wy +
            image[y1, x1] * wx * wy)

def perlin_warp(image, scale=30, strength=20):
    _, _, h, w = image.shape
    dev = image.device
    def gen_perlin(shape, octaves=4):
        noise = torch.zeros(shape, device=dev)
        amp = 1.0; freq = 1.0
        for _ in range(octaves):
            px = torch.rand(1, device=dev) * 2 * np.pi
            py = torch.rand(1, device=dev) * 2 * np.pi
            y = torch.linspace(0, freq * 2 * np.pi, shape[0], device=dev)
            x = torch.linspace(0, freq * 2 * np.pi, shape[1], device=dev)
            yy, xx = torch.meshgrid(y, x, indexing='ij')
            noise += amp * (torch.sin(xx + px) * torch.cos(yy + py) +
                            torch.cos(xx * 1.3 + py) * torch.sin(yy * 1.7 + px))
            amp *= 0.5; freq *= 2.0
        return noise / (noise.abs().max() + 1e-8)
    dx = gen_perlin((h, w)) * strength; dy = gen_perlin((h, w)) * strength
    y_coords = torch.arange(h, dtype=torch.float32, device=dev).view(h, 1).expand(h, w)
    x_coords = torch.arange(w, dtype=torch.float32, device=dev).view(1, w).expand(h, w)
    new_y = torch.clamp(y_coords + dy, 0, h - 1); new_x = torch.clamp(x_coords + dx, 0, w - 1)
    warped = torch.zeros_like(image)
    for c in range(image.shape[1]):
        warped[0, c] = bilinear_sample(image[0, c], new_x, new_y)
    return warped

def psychedelic_color_shift(image):
    hue_shift = random.uniform(-0.3, 0.3); sat_mult = random.uniform(0.7, 1.5); bright = random.uniform(0.9, 1.1)
    result = image.clone() * bright
    if random.random() > 0.5:
        perm = list(range(3)); random.shuffle(perm); result[0] = result[0, perm]
    result[0, 0] = result[0, 0] + hue_shift; result[0, 1] = result[0, 1] * sat_mult
    return torch.clamp(result, 0, 1)

def swirl_transform(image, strength=None):
    _, _, h, w = image.shape; dev = image.device
    center_y = random.uniform(0.2, 0.8) * h; center_x = random.uniform(0.2, 0.8) * w
    if strength is None: strength = random.uniform(0.5, 3.0)
    y_grid = torch.arange(h, dtype=torch.float32, device=dev).view(h, 1).expand(h, w)
    x_grid = torch.arange(w, dtype=torch.float32, device=dev).view(1, w).expand(h, w)
    dy = y_grid - center_y; dx = x_grid - center_x
    radius = torch.sqrt(dx ** 2 + dy ** 2); angle = torch.atan2(dy, dx)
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
    _, _, h, w = parent1.shape; dev = parent1.device
    y_grid = torch.arange(h, device=dev).view(h, 1).expand(h, w).float()
    x_grid = torch.arange(w, device=dev).view(1, w).expand(h, w).float()
    mask = torch.zeros(h, w, device=dev)
    for _ in range(num_blobs):
        sy, sx = random.randint(0, h - 1), random.randint(0, w - 1)
        dist = torch.sqrt((y_grid - sy) ** 2 + (x_grid - sx) ** 2)
        blob_size = random.uniform(h * 0.2, h * 0.5)
        blob = torch.exp(-(dist ** 2) / (2 * blob_size ** 2))
        if random.random() > 0.5: mask = torch.max(mask, blob)
    mask_np = mask.cpu().numpy(); mask_smooth = gaussian_filter(mask_np, sigma=2)
    mask = torch.from_numpy(mask_smooth).to(dev).unsqueeze(0).unsqueeze(0).expand_as(parent1)
    return parent1 * mask + parent2 * (1 - mask)

def kaleidoscope_mutation(image, num_sectors=4):
    _, _, h, w = image.shape; dev = image.device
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
        cos_t = np.cos(rotation_angle); sin_t = np.sin(rotation_angle)
        rotated_y = y_grid * cos_t - x_grid * sin_t
        rotated_x = y_grid * sin_t + x_grid * cos_t
        src_y = torch.clamp((rotated_y + center_y).long(), 0, h - 1)
        src_x = torch.clamp((rotated_x + center_x).long(), 0, w - 1)
        for c in range(image.shape[1]):
            result[0, c] = torch.where(sector_mask, image[0, c, src_y, src_x], result[0, c])
    return result

def spectral_shift(image):
    img_fft = torch.fft.fft2(image, dim=(-2, -1))
    img_fft_shifted = torch.fft.fftshift(img_fft, dim=(-2, -1))
    _, _, h, w = image.shape
    shift_y = random.randint(-h // 4, h // 4); shift_x = random.randint(-w // 4, w // 4)
    img_fft_shifted = torch.roll(img_fft_shifted, shifts=(shift_y, shift_x), dims=(-2, -1))
    img_fft_unshifted = torch.fft.ifftshift(img_fft_shifted, dim=(-2, -1))
    result = torch.fft.ifft2(img_fft_unshifted, dim=(-2, -1)).real
    return torch.clamp(result, 0, 1)

def smooth_noise_mutation(image, strength=0.05):
    noise = torch.randn_like(image) * strength
    noise_np = noise.cpu().numpy()
    noise_smooth = np.zeros_like(noise_np)
    for c in range(noise_np.shape[1]):
        noise_smooth[0, c] = gaussian_filter(noise_np[0, c], sigma=2.0)
    noise_smooth = torch.from_numpy(noise_smooth).to(image.device)
    return torch.clamp(image + noise_smooth, 0, 1)

def geometric_mutation(image, max_rotation=15):
    if random.random() < 0.5: image = TF.rotate(image, random.uniform(-max_rotation, max_rotation))
    if random.random() < 0.5: image = TF.hflip(image)
    if random.random() < 0.3: image = TF.vflip(image)
    if random.random() < 0.5:
        _, _, h, w = image.shape
        crop_size = random.uniform(0.9, 1.0)
        ch, cw = int(h * crop_size), int(w * crop_size)
        image = TF.center_crop(image, (ch, cw)); image = TF.resize(image, (h, w))
    return image

PSYCHEDELIC_STRATEGIES = [
    'perlin_warp', 'color_shift', 'swirl', 'organic_mix',
    'kaleidoscope', 'spectral_shift', 'smooth_noise', 'geometric'
]

def apply_psychedelic_mutation(parent, parent2=None):
    strategy = random.choice(PSYCHEDELIC_STRATEGIES)
    parent_denorm = denormalize_from_model(parent)
    try:
        if strategy == 'perlin_warp':
            child = perlin_warp(parent_denorm, scale=random.uniform(20, 50), strength=random.uniform(10, 40))
        elif strategy == 'color_shift':
            child = psychedelic_color_shift(parent_denorm)
        elif strategy == 'swirl':
            child = swirl_transform(parent_denorm)
        elif strategy == 'organic_mix':
            p2_denorm = denormalize_from_model(parent2) if parent2 is not None else denormalize_from_model(parent)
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
        if child.shape != parent.shape: child = parent_denorm
        return normalize_for_model(child)
    except Exception:
        return parent.clone()

# =============================================================================
# CIFAR-100 Models
# =============================================================================

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, stride=1, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * 4:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * 4, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * 4))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.dropout(out)
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        return F.relu(out)

class ResNetCIFAR(nn.Module):
    def __init__(self, block, num_blocks, num_classes=100, dropout_rate=0.0, fc_dropout=0.5):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], 1, dropout_rate)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], 2, dropout_rate)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], 2, dropout_rate)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], 2, dropout_rate)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_dropout = nn.Dropout(fc_dropout)
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01); nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, num_blocks, stride, dropout_rate):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(block(self.in_planes, planes, s, dropout_rate))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out); out = self.layer2(out)
        out = self.layer3(out); out = self.layer4(out)
        out = self.avgpool(out); out = torch.flatten(out, 1)
        out = self.fc_dropout(out)
        return self.fc(out)

class WideResNetVictim(nn.Module):
    def __init__(self, name="victim_cifar100"):
        super().__init__()
        self.name = name
        self.num_classes = NUM_CLASSES
        self.model = WideResNet(num_classes=NUM_CLASSES, pretrained=None)
        ckpt = torch.load(VICTIM_CHECKPOINT, map_location='cpu', weights_only=True)
        self.model.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded WideResNet checkpoint (acc: {ckpt.get('test_accuracy', 'N/A')})")
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        ])
        testset = datasets.CIFAR100(root=DATA_ROOT, train=False, download=False, transform=transform_test)
        self.testloader = DataLoader(testset, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        return self.model(x.to(device))

    def test_model(self):
        self.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(device), labels.to(device)
                _, predicted = torch.max(self.model(images), 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"Victim accuracy: {100 * acc:.2f}%")
        return acc

class ResNet50Surrogate(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.model = ResNetCIFAR(Bottleneck, [3, 4, 6, 3], num_classes,
                                 dropout_rate=0.0, fc_dropout=SURROGATE_DROPOUT)
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        ])
        testset = datasets.CIFAR100(root=DATA_ROOT, train=False, download=False, transform=transform_test)
        self.testloader = DataLoader(testset, batch_size=SURROGATE_BATCH_SIZE,
                                     shuffle=False, num_workers=2, pin_memory=True)
        self.test_accuracy_list = []

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        return self.model(x.to(device))

    def validate_model(self):
        correct = total = 0
        model = nn.DataParallel(self).to(device) if torch.cuda.is_available() else self
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(device), labels.to(device)
                _, predicted = torch.max(model(images), 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"Accuracy on test set is: {100 * acc:.2f}%")
        self.test_accuracy_list.append(acc)
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return acc

    def test_model(self):
        correct = total = 0
        model = nn.DataParallel(self).to(device) if torch.cuda.is_available() else self
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(device), labels.to(device)
                _, predicted = torch.max(model(images), 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"Surrogate accuracy: {100 * acc:.2f}%")
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return acc

    def train_model(self, train_loader, criterion, optimizer, n_epochs=50, print_every=500,
                    model_name="pop_sweep_surrogate_cifar100"):
        if torch.cuda.is_available():
            model = nn.DataParallel(self).to(device)
        else:
            model = self

        best_acc = 0.0
        best_state = None
        patience_counter = 0

        for epoch in range(n_epochs):
            self.train()
            running_loss = correct = total = 0
            start = time.time()
            start_epoch = time.time()

            for i, (inputs, labels) in enumerate(train_loader):
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                try:
                    labels = labels.view(-1, NUM_CLASSES).float()
                except RuntimeError:
                    labels = torch.tensor([[1.0 if j == l else 0.0 for j in range(NUM_CLASSES)]
                                           for l in labels], device=device, dtype=torch.float)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                _, labels_idx = torch.max(labels.data, 1)
                total += labels.size(0)
                correct += (predicted == labels_idx).sum().item()

                if i % print_every == print_every - 1:
                    print(f'[{epoch+1}, {i+1:5d}] loss: {running_loss/print_every:.3f} '
                          f'accuracy: {100*correct/total:.2f}% time: {time.time()-start:.1f}s')
                    running_loss = correct = total = 0
                    start = time.time()

            print(f'Epoch {epoch+1} took {time.time()-start_epoch:.1f}s')
            val_acc = self.validate_model()
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}
                patience_counter = 0
                print(f"  New best model! Val Acc: {100 * val_acc:.2f}%")
            else:
                patience_counter += 1
            print(f"Saved model checkpoint!")
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            if patience_counter >= 3:
                print(f"  Early stopping at epoch {epoch+1} (no improvement for 3 epochs)")
                break

        if best_state is not None:
            self.load_state_dict(best_state)
        print(f"Max accuracy: {max(self.test_accuracy_list):.4f}")

# =============================================================================
# Data Generation & Helpers
# =============================================================================

def load_imagenet_images(image_dir, num_images, image_size=32, batch_size=500):
    image_paths = []
    for ext in ['*.jpg', '*.JPEG', '*.png', '*.jpeg']:
        image_paths.extend(glob.glob(f"{image_dir}/**/{ext}", recursive=True))
        image_paths.extend(glob.glob(f"{image_dir}/{ext}"))
    if not image_paths:
        return []
    sampled = random.sample(image_paths, min(num_images, len(image_paths)))
    transform = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
    data = []
    for b in range(0, len(sampled), batch_size):
        batch_paths = sampled[b:b + batch_size]
        arrays = []
        for path in batch_paths:
            try:
                img = Image.open(path).convert('RGB')
                arrays.append(transform(img).numpy())
                img.close()
            except Exception:
                continue
        if arrays:
            batch_tensor = torch.from_numpy(np.stack(arrays))
            normalized = normalize_for_model(batch_tensor)
            data.extend([img.cpu() for img in torch.split(normalized, 1, dim=0)])
            del batch_tensor, normalized
        gc.collect()
    return data

def generate_random_data_cifar100(num_images):
    data = load_imagenet_images(IMAGENET_SAMPLED_DIR, num_images, image_size=IMAGE_SIZE)
    if len(data) < num_images:
        for i in range(num_images - len(data)):
            img = torch.rand((1, 3, IMAGE_SIZE, IMAGE_SIZE))
            data.append(normalize_for_model(img).cpu())
    return data

def save_tensor_list_to_file(tensor_list, file_path):
    tensor_array_input  = [x[0].detach().cpu().numpy() for x in tensor_list]
    tensor_array_labels = [x[1].detach().cpu().numpy() for x in tensor_list]
    np.save(file_path + "_input",  tensor_array_input)
    np.save(file_path + "_labels", tensor_array_labels)

class MmapDataset(Dataset):
    def __init__(self, data_dir):
        file_list = os.listdir(data_dir)
        input_files  = sorted([x for x in file_list if "_input" in x])
        label_files  = sorted([x for x in file_list if "_labels" in x])
        self.cumulative_sizes = [0]
        self._mmap_data   = OrderedDict()
        self._mmap_labels = OrderedDict()
        self._max_open = 256
        self.input_files = [os.path.join(data_dir, f) for f in input_files]
        self.label_files = [os.path.join(data_dir, f) for f in label_files]
        for fname in self.input_files:
            arr = np.load(fname, mmap_mode='r')
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + arr.shape[0])
        self.total_samples = self.cumulative_sizes[-1]
        print(f"  Loaded {self.total_samples} samples from {len(input_files)} files (mmap)")

    def __len__(self):
        return self.total_samples

    def _get_mmap(self, file_idx):
        if file_idx in self._mmap_data:
            self._mmap_data.move_to_end(file_idx); self._mmap_labels.move_to_end(file_idx)
            return self._mmap_data[file_idx], self._mmap_labels[file_idx]
        if len(self._mmap_data) >= self._max_open:
            oldest = next(iter(self._mmap_data))
            del self._mmap_data[oldest], self._mmap_labels[oldest]
        d = np.load(self.input_files[file_idx], mmap_mode='r')
        l = np.load(self.label_files[file_idx], mmap_mode='r')
        self._mmap_data[file_idx] = d; self._mmap_labels[file_idx] = l
        return d, l

    def __getitem__(self, idx):
        file_idx = bisect.bisect_right(self.cumulative_sizes, idx) - 1
        sample_idx = idx - self.cumulative_sizes[file_idx]
        d, l = self._get_mmap(file_idx)
        data   = np.squeeze(d[sample_idx]).copy().astype(np.float32)
        labels = np.squeeze(l[sample_idx]).copy().astype(np.float32)
        return torch.from_numpy(data), torch.from_numpy(labels)

# =============================================================================
# Class-Balanced Fitness & Multi-Stage Selection
# =============================================================================

def class_balanced_fitness(population, epsilon, class_balance_weight, num_classes):
    predictions_tensor = torch.cat([ind[1] for ind in population])
    max_probs, predicted_classes = torch.max(predictions_tensor, dim=1)
    dev = predictions_tensor.device
    boundary_fitness = torch.clamp(max_probs - epsilon, min=0.0)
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

def multi_stage_selection(population, fitnesses, predicted_classes, k, num_classes):
    n = len(population)
    min_per_class = max(1, k // (num_classes * 3))
    class_populations = defaultdict(list)
    for idx in range(n):
        pred_class = predicted_classes[idx]
        class_populations[pred_class].append((idx, fitnesses[idx]))
    selected_indices = set()
    for class_id in range(num_classes):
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

# =============================================================================
# Generation Memory
# =============================================================================

class GenerationMemory:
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

    def record_generation(self, generation, population, fitnesses, file_path):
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
                    'count': int(class_count), 'avg_fitness': float(np.mean(class_fitnesses)),
                    'min_fitness': float(np.min(class_fitnesses)),
                    'avg_confidence': float(np.mean(max_probs[class_mask])),
                    'best_sample_indices': best_sample_indices, 'all_indices': class_indices
                }
                self.class_generation_map[class_id].append(generation)
                self.class_last_seen[class_id] = generation
                avg_fitness = class_stats[class_id]['avg_fitness']
                if class_id not in self.class_best_generation or avg_fitness < self.class_best_generation[class_id][1]:
                    self.class_best_generation[class_id] = (generation, avg_fitness)
        self.generation_stats[generation] = {
            'file_path': file_path, 'class_stats': class_stats,
            'total_samples': len(population), 'avg_fitness': float(np.mean(fitnesses)),
            'unique_classes': len(class_stats)
        }
        self._save_best_samples_cache(generation, population, class_stats, file_path)

    def _save_best_samples_cache(self, generation, population, class_stats, file_path):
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
                            'input': input_tensor.cpu(), 'prediction': prediction_tensor.cpu(),
                            'fitness': stats['avg_fitness']
                        })
                if len(best_samples_list) > 0:
                    best_samples_dict[class_id] = best_samples_list
            torch.save(best_samples_dict, cache_path)
        except Exception as e:
            print(f"Warning: Failed to save best samples cache for generation {generation}: {e}")

    def detect_class_dominance(self, generation, population):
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
        for class_id in overrepresented_classes:
            class_ratio = class_counts[class_id] / total_samples
            if class_ratio > dominance_threshold:
                dominant_classes.append(class_id)
        should_inject = (len(dominant_classes) > 0 and len(underrepresented_classes) > 0)
        return {
            'should_inject': should_inject, 'dominant_classes': dominant_classes,
            'dominant_class': int(max_class), 'dominant_ratio': float(max_class_ratio),
            'missing_classes': underrepresented_classes,
            'underrepresented_classes': underrepresented_classes,
        }

    def get_historical_samples_for_injection(self, target_classes, num_samples):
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
            max_gen = max(valid_generations)
            weights = [(g / max_gen) ** 0.5 + 0.1 for g in valid_generations]
            num_gens_to_sample = min(3, len(valid_generations))
            sampled_generations = list(set(random.choices(valid_generations, weights=weights, k=num_gens_to_sample)))
            samples_per_gen = max(1, samples_per_class // len(sampled_generations))
            for gen in sampled_generations:
                gen_stats = self.generation_stats[gen]
                if class_id not in gen_stats['class_stats']:
                    continue
                class_stats = gen_stats['class_stats'][class_id]
                available_indices = class_stats['best_sample_indices']
                selected_indices = random.sample(available_indices, min(samples_per_gen, len(available_indices)))
                samples_to_load.append({
                    'generation': gen, 'class_id': class_id, 'indices': selected_indices,
                    'file_path': gen_stats['file_path'], 'avg_fitness': class_stats['avg_fitness']
                })
        if len(samples_to_load) == 0:
            return None
        historical_samples = []
        samples_by_generation = {}
        for si in samples_to_load:
            gen = si['generation']
            if gen not in samples_by_generation:
                samples_by_generation[gen] = []
            samples_by_generation[gen].append(si)
        for gen, sample_infos in samples_by_generation.items():
            try:
                cache_path = sample_infos[0]['file_path'] + "_best_per_class.pt"
                if os.path.exists(cache_path):
                    best_samples_dict = torch.load(cache_path, map_location='cpu')
                    for si in sample_infos:
                        class_id = si['class_id']
                        max_samples = self.samples_per_class_cache if self.samples_per_class_cache is not None else 500
                        samples_needed = min(len(si['indices']), max_samples)
                        if class_id in best_samples_dict:
                            class_samples = best_samples_dict[class_id][:samples_needed]
                            for sample in class_samples:
                                historical_samples.append((sample['input'].cpu(), sample['prediction'].cpu(), sample['fitness']))
                    del best_samples_dict
                    gc.collect()
            except Exception as e:
                print(f"Warning: Failed to load cache for generation {gen}: {e}")
        return historical_samples if len(historical_samples) > 0 else None

# =============================================================================
# ASR Evaluation
# =============================================================================

def get_correct_loader(model, data_loader):
    model.eval()
    correct_images, correct_labels = [], []
    input_shape = None
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if input_shape is None:
                input_shape = tuple(inputs.shape[1:])
            _, predicted = torch.max(model(inputs), 1)
            mask = predicted == labels
            correct_images.append(inputs[mask])
            correct_labels.append(labels[mask])
    correct_images = torch.cat(correct_images, dim=0)
    correct_labels = torch.cat(correct_labels, dim=0)
    ds = TensorDataset(correct_images, correct_labels)
    return DataLoader(ds, batch_size=data_loader.batch_size, shuffle=False), input_shape

def evaluate_asr(surrogate_model, victim_model, num_classes, data_loader):
    new_loader, input_shape = get_correct_loader(surrogate_model, data_loader)
    loss_fn = nn.CrossEntropyLoss()
    total_fooled = 0
    for images, labels in new_loader:
        clf = PyTorchClassifier(model=surrogate_model, loss=loss_fn,
                                input_shape=input_shape, nb_classes=num_classes)
        pgd = ProjectedGradientDescentPyTorch(estimator=clf, max_iter=random.randint(10, 20),
                                              eps=30/255, num_random_init=1)
        x_adv = torch.from_numpy(pgd.generate(x=images.cpu().numpy())).to(device)
        victim_model.eval()
        adv_preds = victim_model(x_adv).argmax(dim=1)
        total_fooled += (labels.to(device) != adv_preds).sum().item()
    return total_fooled / len(new_loader.sampler)

# =============================================================================
# Enhanced BAM Extractor (no post-hoc smoothing, vanilla victim)
# =============================================================================

class EnhancedBAMExtractor:
    """Enhanced BAM with class-balanced fitness, psychedelic mutations, generation memory."""

    def __init__(self, model, data_generator_fn, num_classes, model_name, class_balance_weight=15.0):
        self.device = device
        self.model = model.to(self.device)
        if torch.cuda.is_available():
            self.model = nn.DataParallel(self.model)
        self.query_counter = 0
        self.avg_fitness = []
        self.data_generator_fn = data_generator_fn
        self.num_classes = num_classes
        self.model_name = model_name
        self.class_balance_weight = class_balance_weight
        self.generation_memory = GenerationMemory(num_classes=num_classes, enable_multipath=True)

    def fitness(self, population, epsilon):
        fitnesses, predicted_classes = class_balanced_fitness(
            population, epsilon, self.class_balance_weight, self.num_classes)
        return fitnesses, predicted_classes

    def generate_population(self, size, generations):
        random_data = self.data_generator_fn(size)
        return self._query_and_save(random_data, 0, generations)

    def select(self, population, fitnesses, predicted_classes, k):
        return multi_stage_selection(population, fitnesses, predicted_classes, k, self.num_classes)

    def create_new_generation_psychedelic(self, top_k_population, population_size):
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

    def _query_and_save(self, population, cur_gen, generations):
        max_batch = Config.instance["genetic_alg_prediction_max_batch_size"]
        cur_dataset = []
        save_dataset = []
        with torch.inference_mode():
            for i in range(0, len(population), max_batch):
                batch = torch.cat(population[i:i + max_batch], dim=0).to(self.device)
                logits = self.model(batch).float()
                probs = F.softmax(logits, dim=1)
                for j in range(probs.shape[0]):
                    cur_dataset.append((population[i + j].cpu(), probs[j:j+1].cpu()))
                    save_dataset.append((population[i + j].cpu(), logits[j:j+1].cpu()))
                self.query_counter += batch.shape[0]
                del batch, logits, probs
                if (i // max_batch) % 10 == 0:
                    gc.collect(); torch.cuda.empty_cache()
        gc.collect(); torch.cuda.empty_cache()
        data_dir = Config.instance["data_directory"]
        dest = f"{data_dir}/{self.model_name}/{generations}_generations"
        os.makedirs(dest, exist_ok=True)
        fpath = f"{dest}/Toward_proxy_dataset_confidence_{generations}_batch_{cur_gen}"
        save_tensor_list_to_file(save_dataset, fpath)
        return cur_dataset

    def run(self, generations, k, epsilon, population_size, search_spread):
        population = self.generate_population(population_size, generations)
        for gen in range(generations):
            gc.collect()
            t0 = time.time()
            fitnesses, predicted_classes = self.fitness(population, epsilon)
            fitness_avg = mean(fitnesses)
            self.avg_fitness.append(fitness_avg)

            data_dir = Config.instance["data_directory"]
            directory = f"{data_dir}/{self.model_name}/{generations}_generations"
            file_path_for_memory = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{gen}"
            self.generation_memory.record_generation(gen, population, fitnesses, file_path_for_memory)

            top_k = self.select(population, fitnesses, predicted_classes, k)

            dominance_info = self.generation_memory.detect_class_dominance(gen, population)
            if dominance_info['should_inject']:
                num_to_inject = int(k * self.generation_memory.injection_ratio)
                historical_samples = self.generation_memory.get_historical_samples_for_injection(
                    dominance_info.get('missing_classes',
                                      dominance_info.get('underrepresented_classes', [])),
                    num_samples=num_to_inject
                )
                if historical_samples is not None and len(historical_samples) > 0:
                    injected = [(s[0], s[1]) for s in historical_samples]
                    n_inject = min(len(injected), num_to_inject, len(top_k) // 2)
                    top_k = top_k[:-n_inject] + injected[:n_inject]
                    print(f"  Injected {n_inject} historical samples for underrepresented classes")

            gc.collect()
            new_pop = self.create_new_generation_psychedelic(top_k, population_size)
            gc.collect()
            population = self._query_and_save(new_pop, gen, generations)
            gc.collect()

            preds = torch.cat([ind[1] for ind in population])
            pred_classes = torch.argmax(preds, dim=1)
            unique, counts = torch.unique(pred_classes, return_counts=True)
            n_classes = len(unique)
            print(f"Generation {gen}, avg fitness: {fitness_avg:.5f}, "
                  f"classes: {n_classes}/{self.num_classes}, time: {time.time()-t0:.3f}s")
        return population

# =============================================================================
# Main Sweep
# =============================================================================

def main():
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(BASE_DIR, f"results_pop_sweep_cifar100_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    json_path = os.path.join(results_dir, "sweep_results.json")
    print(f"Results will be saved to: {results_dir}")

    results = {
        "sweep_type": "population_size",
        "dataset": "cifar100",
        "description": "Population size N sweep on CIFAR-100 with fixed k/N=0.2, search_spread=15, generations=30. Enhanced BAM with psychedelic mutations.",
        "parameter_name": "population_size",
        "parameter_values": [],
        "k_values": [],
        "victim_accuracy": [],
        "surrogate_accuracy": [],
        "attack_success_rate": [],
        "num_queries": [],
        "fixed_params": {
            "k_ratio": BAM_K_RATIO,
            "generations": BAM_GENERATIONS,
            "epsilon": BAM_EPSILON,
            "search_spread": BAM_SPREAD,
            "surrogate_epochs": SURROGATE_EPOCHS,
            "class_balance_weight": CLASS_BALANCE_WEIGHT,
        },
    }

    # Step 1: Load victim ONCE (pretrained WideResNet)
    print("\n" + "="*80)
    print("LOADING VICTIM (pretrained WideResNet)")
    print("="*80)

    victim = WideResNetVictim(name="victim_pop_sweep_cifar100")
    victim.to(device)
    victim.eval()
    victim_acc_baseline = victim.test_model()
    results["victim_accuracy_baseline"] = victim_acc_baseline * 100

    victim_state = {k: v.cpu().clone() for k, v in victim.model.state_dict().items()}

    # Step 2: Sweep population sizes
    skip_values = set()
    if '--skip' in sys.argv:
        idx = sys.argv.index('--skip')
        for v in sys.argv[idx+1:]:
            try:
                skip_values.add(int(v))
            except ValueError:
                break
        print(f"Skipping already-completed N values: {sorted(skip_values)}")

    for pop_size in POPULATION_VALUES:
        if pop_size in skip_values:
            print(f"\n  Skipping N={pop_size} (already completed)")
            continue
        k = int(pop_size * BAM_K_RATIO)
        Config.init(pop_size, k)
        config = Config.instance

        print("\n" + "="*80)
        print(f"POPULATION SIZE N={pop_size}, k={k} (CIFAR-100)")
        print("="*80)

        bam_dir = os.path.join(BAM_DATA_DIR, f"pop_sweep_N{pop_size}_ResNet50Surrogate")
        if os.path.exists(bam_dir):
            shutil.rmtree(bam_dir)

        # Reload victim
        victim_run = WideResNetVictim(name=f"victim_N{pop_size}")
        victim_run.model.load_state_dict(victim_state)
        victim_run.to(device)
        victim_run.eval()
        victim_acc = victim_acc_baseline

        Config.instance['data_directory'] = bam_dir
        Config.instance['destination_folder'] = '{data_directory}/ResNet50Surrogate/{generations}_generations'
        Config.instance['file_path_confidence_batch'] = '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy'

        # Run enhanced BAM
        print(f"\n[Step 1] Running enhanced BAM with N={pop_size}, k={k}...")
        victim_run.train()
        extractor = EnhancedBAMExtractor(
            model=victim_run,
            data_generator_fn=generate_random_data_cifar100,
            num_classes=NUM_CLASSES,
            model_name="ResNet50Surrogate",
            class_balance_weight=CLASS_BALANCE_WEIGHT,
        )
        extractor.run(
            generations=config["generations"],
            k=config["k"],
            epsilon=config["epsilon"],
            population_size=config["population_size"],
            search_spread=config["search_spread"],
        )
        num_queries = extractor.query_counter
        print(f"Total queries: {num_queries}")

        del extractor, victim_run
        gc.collect(); torch.cuda.empty_cache()

        # Train surrogate
        print(f"\n[Step 2] Training surrogate (N={pop_size})...")
        dest = os.path.join(bam_dir, "ResNet50Surrogate",
                            f"{config['generations']}_generations")
        dataset = MmapDataset(dest)
        dataloader = DataLoader(dataset, batch_size=config["batch_size"],
                                shuffle=True, num_workers=2, pin_memory=True)
        surrogate = ResNet50Surrogate()
        surrogate.to(device)
        criterion = nn.MSELoss().to(device)
        optimizer = optim.AdamW(surrogate.parameters(), lr=SURROGATE_LR,
                                weight_decay=SURROGATE_WEIGHT_DECAY)
        surrogate.train_model(dataloader, criterion, optimizer, n_epochs=config["epochs"])
        surrogate_acc = surrogate.test_model()

        if hasattr(dataset, '_mmap_data'):
            dataset._mmap_data.clear(); dataset._mmap_labels.clear()
        del dataloader, dataset
        gc.collect(); torch.cuda.empty_cache()

        # ASR evaluation
        print(f"\n[Step 3] Evaluating ASR (N={pop_size})...")
        victim_asr = WideResNetVictim(name="victim_asr")
        victim_asr.model.load_state_dict(victim_state)
        victim_asr.to(device)
        victim_asr.eval()

        asr = evaluate_asr(surrogate, victim_asr, NUM_CLASSES, surrogate.testloader)
        print(f"ASR (PGD transfer): {asr*100:.2f}%")

        del surrogate, victim_asr
        gc.collect(); torch.cuda.empty_cache()

        # Record
        results["parameter_values"].append(pop_size)
        results["k_values"].append(k)
        results["victim_accuracy"].append(victim_acc * 100)
        results["surrogate_accuracy"].append(surrogate_acc * 100)
        results["attack_success_rate"].append(asr * 100)
        results["num_queries"].append(num_queries)

        print(f"\n  >> N={pop_size} | k={k} | Victim: {victim_acc*100:.2f}% | "
              f"Surrogate: {surrogate_acc*100:.2f}% | ASR: {asr*100:.2f}% | Queries: {num_queries}")

        # Incremental save
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Results saved to {json_path}")

        # Clean up BAM data
        if os.path.isdir(bam_dir):
            shutil.rmtree(bam_dir)
            print(f"  Cleaned up BAM data: {bam_dir}")

    # Final summary
    print("\n" + "="*80)
    print("POPULATION SIZE SWEEP COMPLETE — CIFAR-100")
    print("="*80)
    print(f"{'N':<10} {'k':<8} {'Victim Acc':<14} {'Surrogate Acc':<16} {'ASR':<10} {'Queries':<10}")
    print("-"*70)
    for i, n in enumerate(results["parameter_values"]):
        print(f"{n:<10} {results['k_values'][i]:<8} {results['victim_accuracy'][i]:<14.2f} "
              f"{results['surrogate_accuracy'][i]:<16.2f} "
              f"{results['attack_success_rate'][i]:<10.2f} "
              f"{results['num_queries'][i]:<10}")
    print(f"\nFull results: {json_path}")


if __name__ == "__main__":
    main()
