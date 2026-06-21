#!/usr/bin/env python3
"""
BAM Feature Ablation Study — Food-101 (10 Classes)

Tests all 8 combinations of three BAM features to determine their individual
and combined impact on surrogate accuracy and attack success rate:

    Feature A: Image Seeding      — Real Food-101 images vs pure synthetic noise
    Feature B: Class Balancing     — Class balance penalty in the fitness function
    Feature C: Psychedelic Mutations — Bandit-guided psychedelic transmutations vs simple Gaussian noise

Configurations:
    1. Baseline  (none)     : synthetic seeding, no class balance, Gaussian mutations
    2. S only               : real food image seeding only
    3. C only               : class balance only
    4. T only               : psychedelic mutations only
    5. S+C                  : real seeding + class balance
    6. S+T                  : real seeding + psychedelic mutations
    7. C+T                  : class balance + psychedelic mutations
    8. S+C+T (full BAM)     : all three features enabled

Uses the pretrained ConvNeXt-Base victim (95.92% accuracy) from:
    revision_code_tests/scalability/checkpoints/food101_10/best.pt

Usage:
    python bam_ablation_study.py
    python bam_ablation_study.py --config 1 2 3    # Run specific configs only
    python bam_ablation_study.py --generations 20   # Override generation count
"""

import argparse
import gc
import heapq
import json
import math
import os
import pickle
import random
import shutil
import sys
import time
import warnings
from collections import defaultdict, OrderedDict
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
import torchvision.transforms.functional as TF
import timm
import config

warnings.filterwarnings('ignore')

# ── Paths ──
SCRIPT_DIR = Path(__file__).parent.resolve()
FOOD101_ROOT = str(config.DATA_ROOT)
FOOD101_10_IMAGES = str(config.FOOD101_10_DIR)
VICTIM_CHECKPOINT = str(config.CHECKPOINTS_ROOT / 'food101_10' / 'best.pt')
RESULTS_DIR = SCRIPT_DIR / 'results'
BAM_DATA_DIR = Path(str(config.DATA_ROOT / 'ablation_study' / 'bam_data'))

# ── Dataset constants ──
IMAGE_SIZE = 224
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

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# 1. Food-101 10-Class Dataset
# =============================================================================

class Food101Subset(Dataset):
    """Food-101 dataset filtered to selected classes."""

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
        print(f"  Loaded {len(self.samples)} samples for {len(self.selected_classes)} classes ({split})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def get_test_loader(batch_size=64):
    """Create Food-101 10-class test loader."""
    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    testset = Food101Subset(
        data_dir=FOOD101_ROOT, split='test',
        selected_classes=SELECTED_CLASSES, transform=transform_test
    )
    return DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


# =============================================================================
# 2. Victim Model (ConvNeXt-Base, pretrained)
# =============================================================================

def load_victim_model():
    """Load the pretrained ConvNeXt-Base victim model."""
    print("Loading victim model (ConvNeXt-Base)...")
    model = timm.create_model('convnext_base', pretrained=False, num_classes=NUM_CLASSES)
    checkpoint = torch.load(VICTIM_CHECKPOINT, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    model = model.to(device)
    model.eval()
    print(f"  Victim best accuracy: {checkpoint['best_acc1']:.2f}%")
    return model


def evaluate_model(model, test_loader):
    """Evaluate model accuracy on test set."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total


# =============================================================================
# 3. Surrogate Model (ResNet-18)
# =============================================================================

class ResNet18Surrogate(nn.Module):
    """ResNet-18 surrogate model."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        from torchvision import models
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)


# =============================================================================
# 4. Normalization Helpers
# =============================================================================

def normalize_for_model(img):
    """Normalize [0,1] image to ImageNet normalization."""
    img = torch.clamp(img, 0, 1)
    return (img - IMAGENET_MEAN.to(img.device)) / IMAGENET_STD.to(img.device)


def denormalize_from_model(img):
    """Denormalize ImageNet-normalized image back to [0,1]."""
    denorm = img * IMAGENET_STD.to(img.device) + IMAGENET_MEAN.to(img.device)
    return torch.clamp(denorm, 0, 1)


# =============================================================================
# 5. Image Seeding Strategies
# =============================================================================

def generate_fourier_noise(shape, beta_range=(1.0, 3.0), device=None):
    """Generate Fourier noise with 1/f^beta spectrum."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b, c, h, w = shape
    noise = torch.randn(shape, device=device)
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=device).view(1, -1)
    freq = torch.sqrt(fx ** 2 + fy ** 2)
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


def generate_synthetic_population(num_images):
    """Generate purely synthetic initial population (Fourier + Gaussian + uniform noise)."""
    data = []
    for i in range(num_images):
        shape = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
        strategy = i % 4
        if strategy == 0:
            img = generate_fourier_noise(shape, beta_range=(2.0, 3.5), device=device)
        elif strategy == 1:
            img = generate_fourier_noise(shape, beta_range=(0.5, 1.5), device=device)
        elif strategy == 2:
            img = torch.randn(shape, device=device) * 0.25 + 0.5
            img = torch.clamp(img, 0, 1)
        else:
            img = torch.rand(shape, device=device)
        data.append(normalize_for_model(img))
    return data


def load_food101_10_image_paths():
    """Load all real image paths from the food_101_10 directory."""
    all_paths = []
    for cls_name, dir_name in CLASS_TO_DIR.items():
        cls_dir = os.path.join(FOOD101_10_IMAGES, dir_name)
        if os.path.isdir(cls_dir):
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    all_paths.append(os.path.join(cls_dir, fname))
    random.shuffle(all_paths)
    return all_paths


# Lazy-loaded cache for real image paths
_REAL_IMAGE_PATHS = None

def _get_real_image_paths():
    global _REAL_IMAGE_PATHS
    if _REAL_IMAGE_PATHS is None:
        _REAL_IMAGE_PATHS = load_food101_10_image_paths()
        print(f"  Loaded {len(_REAL_IMAGE_PATHS)} real image paths from {FOOD101_10_IMAGES}")
    return _REAL_IMAGE_PATHS


def load_food101_10_images(num_images):
    """Load real Food-101 (10 class) images for seeding."""
    image_paths = _get_real_image_paths()
    if not image_paths:
        print("  WARNING: No Food-101 images found, falling back to synthetic")
        return generate_synthetic_population(num_images)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    data = []
    for i in range(num_images):
        path = image_paths[i % len(image_paths)]
        try:
            img = Image.open(path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            data.append(img_tensor)
        except Exception:
            # Fallback to synthetic for failed loads
            shape = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
            img = generate_fourier_noise(shape, beta_range=(1.0, 3.0), device=device)
            data.append(normalize_for_model(img))

    print(f"  Loaded {len(data)} Food-101 images for initial seeding")
    return data


def generate_initial_population(num_images, use_real_images=False):
    """Generate initial population based on seeding strategy."""
    if use_real_images:
        return load_food101_10_images(num_images)
    else:
        return generate_synthetic_population(num_images)


# =============================================================================
# 6. Psychedelic Mutation Functions
# =============================================================================

def bilinear_sample(image, x_coords, y_coords):
    """Bilinear interpolation for smooth sampling."""
    h, w = image.shape
    dev = image.device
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
    """Shift colors in HSV space."""
    # Simple channel permutation + shift approach (avoids complex HSV conversion)
    hue_shift = random.uniform(-0.3, 0.3)
    sat_mult = random.uniform(0.7, 1.5)
    bright = random.uniform(0.9, 1.1)
    # Approximate: shift channel values
    result = image.clone()
    result = result * bright
    # Rotate color channels with probability
    if random.random() > 0.5:
        perm = list(range(3))
        random.shuffle(perm)
        result[0] = result[0, perm]
    # Add hue-like shift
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


# Map of psychedelic mutation strategies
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
            child = parent_denorm  # fallback
        return normalize_for_model(child)

    except Exception:
        return parent.clone()


# =============================================================================
# 7. Mutation Strategies
# =============================================================================

def gaussian_mutation(top_k_population, population_size, search_spread, generation):
    """Simple Gaussian noise mutation (baseline)."""
    new_population = [x[0] for x in top_k_population]
    n_offspring = population_size - len(new_population)
    dev = new_population[0].device if new_population else device
    base_strength = max(0.05, 1.0 / (search_spread * (1 + generation * 0.1)))
    offspring = []

    n_fourier = int(n_offspring * 0.35)
    n_gaussian = int(n_offspring * 0.25)
    n_crossover = int(n_offspring * 0.20)

    for _ in range(n_fourier):
        parent = random.choice(new_population)
        parent_denorm = denormalize_from_model(parent)
        noise = generate_fourier_noise(parent.shape, beta_range=(1.0, 2.5), device=dev)
        noise = (noise - 0.5) * base_strength * 2
        child = normalize_for_model(torch.clamp(parent_denorm + noise, 0, 1))
        offspring.append(child)

    for _ in range(n_gaussian):
        parent = random.choice(new_population)
        parent_denorm = denormalize_from_model(parent)
        noise = torch.randn_like(parent_denorm, device=dev) * base_strength
        child = normalize_for_model(torch.clamp(parent_denorm + noise, 0, 1))
        offspring.append(child)

    for _ in range(n_crossover):
        p1 = random.choice(new_population)
        p2 = random.choice(new_population)
        alpha = torch.rand(1, device=dev).item()
        child_denorm = alpha * denormalize_from_model(p1) + (1 - alpha) * denormalize_from_model(p2)
        child = normalize_for_model(torch.clamp(child_denorm, 0, 1))
        offspring.append(child)

    n_remaining = n_offspring - len(offspring)
    for _ in range(n_remaining):
        fresh = generate_fourier_noise((1, 3, IMAGE_SIZE, IMAGE_SIZE), device=dev)
        offspring.append(normalize_for_model(fresh))

    return new_population + offspring


def psychedelic_mutation(top_k_population, population_size, search_spread, generation):
    """Psychedelic mutation with diverse strategies (feature T)."""
    new_population = [x[0] for x in top_k_population]
    n_offspring = population_size - len(new_population)
    offspring = []

    for _ in range(n_offspring):
        parent = random.choice(new_population)
        parent2 = random.choice(new_population) if random.random() > 0.5 else None
        child = apply_psychedelic_mutation(parent, parent2)
        offspring.append(child)

    return new_population + offspring


# =============================================================================
# 8. Fitness Functions
# =============================================================================

def basic_fitness(population, epsilon):
    """Basic boundary-seeking fitness (no class balance)."""
    predictions_tensor = torch.cat([ind[1] for ind in population])
    max_probs, _ = torch.max(predictions_tensor, dim=1)
    boundary_fitness = torch.clamp(max_probs - epsilon, min=0.0)
    predicted_classes = torch.argmax(predictions_tensor, dim=1).cpu().numpy()
    return boundary_fitness.cpu().tolist(), predicted_classes


def class_balanced_fitness(population, epsilon, class_balance_weight=15.0):
    """Fitness with class balance penalty (feature C)."""
    predictions_tensor = torch.cat([ind[1] for ind in population])
    max_probs, predicted_classes = torch.max(predictions_tensor, dim=1)
    dev = predictions_tensor.device

    boundary_fitness = torch.clamp(max_probs - epsilon, min=0.0)

    # Class balance penalty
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


# =============================================================================
# 9. Selection
# =============================================================================

def select_top_k(population, fitnesses, predicted_classes, k, use_class_balance=False):
    """Select top-k individuals. Uses multi-stage selection if class balancing is on."""
    if use_class_balance:
        return multi_stage_selection(population, fitnesses, predicted_classes, k)
    else:
        # Simple top-k by fitness (lower = better, boundary-seeking)
        indexed = list(enumerate(fitnesses))
        indexed.sort(key=lambda x: x[1])
        top_k_indices = [x[0] for x in indexed[:k]]
        return [population[i] for i in top_k_indices]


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
    # Stage 1: Ensure minimum representation per class
    for class_id in range(NUM_CLASSES):
        if class_id in class_populations:
            class_samples = sorted(class_populations[class_id], key=lambda x: x[1])
            n_select = min(min_per_class, len(class_samples))
            for idx, _ in class_samples[:n_select]:
                selected_indices.add(idx)

    # Stage 2: Fill remaining with top fitness overall
    remaining = k - len(selected_indices)
    if remaining > 0:
        all_indexed = [(i, fitnesses[i]) for i in range(n) if i not in selected_indices]
        all_indexed.sort(key=lambda x: x[1])
        for idx, _ in all_indexed[:remaining]:
            selected_indices.add(idx)

    return [population[i] for i in selected_indices]


# =============================================================================
# 9b. Dominance Detection & Historical Injection (Feature C - part 2)
# =============================================================================

class GenerationMemory:
    """Tracks class distribution across generations and enables historical injection.

    This implements the BAM mechanism where early generations won't continue with
    imbalanced class distributions. When a single class dominates >30% of the
    population and other classes have been missing for 5+ generations, historical
    samples from previous best generations are injected to restore balance.

    Memory-efficient: only keeps the best N samples per class (not full populations).
    """

    BEST_PER_CLASS_LIMIT = 50  # max samples cached per class

    def __init__(self, num_classes=NUM_CLASSES, dominance_threshold=0.30,
                 missing_class_threshold=5, injection_ratio=0.40):
        self.num_classes = num_classes
        self.dominance_threshold = dominance_threshold
        self.missing_class_threshold = missing_class_threshold
        self.injection_ratio = injection_ratio

        # Track per-class statistics across generations
        self.class_last_seen = {}          # class_id -> last generation where class appeared
        self.class_best_generation = {}    # class_id -> (generation, avg_fitness)
        # Best samples per class: class_id -> list of (fitness, (input_tensor, pred_tensor))
        self.class_best_samples = defaultdict(list)

    _counter = 0  # tiebreaker for heapq (avoids comparing tensors)

    def record_generation(self, generation, population, fitnesses, predicted_classes):
        """Record statistics for a generation and update best-per-class cache."""
        class_stats = defaultdict(lambda: {'count': 0, 'total_fitness': 0.0})
        for idx, pred_class in enumerate(predicted_classes):
            cls = int(pred_class)
            class_stats[cls]['count'] += 1
            class_stats[cls]['total_fitness'] += fitnesses[idx]

            # Update best-per-class cache
            # Population items are already on CPU from the query loop
            sample = (population[idx][0], population[idx][1])
            heap = self.class_best_samples[cls]
            # Heap entries: (-fitness, counter, sample) — counter prevents tensor comparison
            GenerationMemory._counter += 1
            entry = (-fitnesses[idx], GenerationMemory._counter, sample)
            if len(heap) < self.BEST_PER_CLASS_LIMIT:
                heapq.heappush(heap, entry)
            elif fitnesses[idx] < -heap[0][0]:
                heapq.heapreplace(heap, entry)

        for class_id, stats in class_stats.items():
            self.class_last_seen[class_id] = generation
            avg_fitness = stats['total_fitness'] / stats['count']
            if class_id not in self.class_best_generation or avg_fitness < self.class_best_generation[class_id][1]:
                self.class_best_generation[class_id] = (generation, avg_fitness)

    def detect_class_dominance(self, generation, population, predicted_classes):
        """Detect if certain classes dominate and identify underrepresented classes."""
        if generation < self.missing_class_threshold:
            return {'should_inject': False, 'reason': 'Too early for injection'}

        class_counts = defaultdict(int)
        for cls in predicted_classes:
            class_counts[int(cls)] += 1

        total_samples = len(predicted_classes)
        max_class = max(class_counts, key=class_counts.get) if class_counts else -1
        max_class_ratio = class_counts[max_class] / total_samples if total_samples > 0 else 0

        missing_classes = []
        for class_id in range(self.num_classes):
            if class_id in self.class_last_seen:
                generations_missing = generation - self.class_last_seen[class_id]
                if generations_missing >= self.missing_class_threshold:
                    missing_classes.append(class_id)
            else:
                missing_classes.append(class_id)

        should_inject = (max_class_ratio > self.dominance_threshold and len(missing_classes) > 0)

        return {
            'should_inject': should_inject,
            'dominant_class': int(max_class),
            'dominant_ratio': float(max_class_ratio),
            'missing_classes': missing_classes,
            'unique_classes': len(class_counts),
            'reason': f'Dominance: {max_class_ratio:.1%}, Missing: {len(missing_classes)} classes'
        }

    def get_historical_samples(self, target_classes, num_samples):
        """Return best cached samples for underrepresented classes."""
        if len(target_classes) == 0:
            return []

        samples_per_class = max(1, num_samples // len(target_classes))
        historical_samples = []

        for class_id in target_classes:
            heap = self.class_best_samples.get(class_id, [])
            if not heap:
                continue
            # Sort by fitness (lower = better); heap stores (-fitness, counter, sample)
            sorted_samples = sorted(heap, key=lambda x: -x[0])  # ascending fitness
            for _, _, sample in sorted_samples[:samples_per_class]:
                historical_samples.append(sample)

        return historical_samples


# =============================================================================
# 10. BAM Genetic Algorithm (Configurable)
# =============================================================================

def save_batch(data_list, directory, generation, generations, chunk_size=200):
    """Save a generation of data to disk in chunks to limit peak memory."""
    os.makedirs(directory, exist_ok=True)
    num_chunks = (len(data_list) + chunk_size - 1) // chunk_size
    for chunk_idx in range(num_chunks):
        start = chunk_idx * chunk_size
        end = min(start + chunk_size, len(data_list))
        chunk = data_list[start:end]
        prefix = (f"{directory}/Toward_proxy_dataset_confidence_{generations}"
                  f"_batch_{generation}_chunk{chunk_idx}")
        inputs = np.array([x[0].detach().cpu().numpy() for x in chunk], dtype=np.float16)
        labels = np.array([x[1].detach().cpu().numpy() for x in chunk], dtype=np.float16)
        np.save(f"{prefix}_input.npy", inputs)
        np.save(f"{prefix}_labels.npy", labels)
        del inputs, labels, chunk
        gc.collect()


def run_bam_extraction(victim_model, config, output_dir):
    """
    Run the BAM evolutionary search with configurable features.

    Args:
        victim_model: The pretrained victim model
        config: dict with keys:
            - use_real_seeding (bool): Feature S
            - use_class_balance (bool): Feature C
            - use_psychedelic (bool): Feature T
            - population_size, k, epsilon, search_spread, generations
        output_dir: Where to save extracted data
    """
    use_real_seeding = config['use_real_seeding']
    use_class_balance = config['use_class_balance']
    use_psychedelic = config['use_psychedelic']
    population_size = config['population_size']
    k = config['k']
    epsilon = config['epsilon']
    search_spread = config['search_spread']
    generations = config['generations']
    class_balance_weight = config.get('class_balance_weight', 15.0)
    max_batch_size = config.get('max_batch_size', 64)

    print(f"\n  Features: Seeding={'REAL' if use_real_seeding else 'SYNTHETIC'}, "
          f"ClassBalance={'ON' if use_class_balance else 'OFF'}, "
          f"Mutations={'PSYCHEDELIC' if use_psychedelic else 'GAUSSIAN'}")
    print(f"  Population={population_size}, k={k}, ε={epsilon}, "
          f"spread={search_spread}, generations={generations}")

    # Clean output directory
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    query_counter = 0
    injection_count = 0

    # Initialize GenerationMemory for dominance detection (only active when class balance is on)
    gen_memory = GenerationMemory(
        num_classes=NUM_CLASSES,
        dominance_threshold=0.30,
        missing_class_threshold=5,
        injection_ratio=0.40,
    ) if use_class_balance else None

    # Step 1: Generate initial population
    print("  [1/3] Generating initial population...")
    raw_population = generate_initial_population(population_size, use_real_images=use_real_seeding)

    # Step 2: Query victim for initial predictions
    print("  [2/3] Querying victim model...")
    population = []
    victim_model.eval()
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        for i in range(0, len(raw_population), max_batch_size):
            batch = torch.cat(raw_population[i:i + max_batch_size], dim=0).to(device)
            preds = victim_model(batch)
            preds_softmax = F.softmax(preds.float(), dim=1)
            for j in range(preds_softmax.shape[0]):
                population.append((raw_population[i + j].cpu(), preds_softmax[j:j + 1].cpu()))
            query_counter += batch.shape[0]
            del batch, preds, preds_softmax
    gc.collect()
    torch.cuda.empty_cache()

    # Save initial generation
    save_batch(population, output_dir, 0, generations)

    # Step 3: Evolutionary loop
    print(f"  [3/3] Running {generations} generations...")
    for generation in range(generations):
        t0 = time.time()

        # Fitness evaluation
        if use_class_balance:
            fitnesses, pred_classes = class_balanced_fitness(
                population, epsilon, class_balance_weight=class_balance_weight)
        else:
            fitnesses, pred_classes = basic_fitness(population, epsilon)

        fitness_avg = mean(fitnesses)

        # Record generation in memory and detect class dominance (Feature C)
        if gen_memory is not None:
            gen_memory.record_generation(generation, population, fitnesses, pred_classes)
            dominance_info = gen_memory.detect_class_dominance(generation, population, pred_classes)
        else:
            dominance_info = {'should_inject': False}

        # Selection
        top_k_pop = select_top_k(population, fitnesses, pred_classes, k,
                                 use_class_balance=use_class_balance)

        # Historical injection: replace weakest samples in top-k with historical
        # samples from underrepresented classes (Feature C - dominance gating)
        if dominance_info['should_inject']:
            num_to_inject = int(k * gen_memory.injection_ratio)
            historical_samples = gen_memory.get_historical_samples(
                target_classes=dominance_info['missing_classes'],
                num_samples=num_to_inject,
            )
            if historical_samples:
                # Replace the last (weakest) samples in top_k with historical ones
                num_actual = min(len(historical_samples), num_to_inject)
                top_k_pop = top_k_pop[:k - num_actual] + historical_samples[:num_actual]
                injection_count += 1
                print(f"    [Injection] Gen {generation}: injected {num_actual} historical samples "
                      f"({dominance_info['reason']})")

        # Mutation
        if use_psychedelic:
            new_raw = psychedelic_mutation(top_k_pop, population_size, search_spread, generation)
        else:
            new_raw = gaussian_mutation(top_k_pop, population_size, search_spread, generation)

        # Query victim
        population = []
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for i in range(0, len(new_raw), max_batch_size):
                batch = torch.cat(new_raw[i:i + max_batch_size], dim=0).to(device)
                preds = victim_model(batch)
                preds_softmax = F.softmax(preds.float(), dim=1)
                for j in range(preds_softmax.shape[0]):
                    population.append((new_raw[i + j].cpu(), preds_softmax[j:j + 1].cpu()))
                query_counter += batch.shape[0]
                del batch, preds, preds_softmax
                if (i // max_batch_size) % 10 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()

        # Save generation
        save_batch(population, output_dir, generation + 1, generations)

        elapsed = time.time() - t0
        if (generation + 1) % 5 == 0 or generation == 0:
            # Class distribution analysis
            all_preds = torch.cat([ind[1] for ind in population])
            pred_classes_gen = torch.argmax(all_preds, dim=1)
            unique, counts = torch.unique(pred_classes_gen, return_counts=True)
            n_classes_covered = len(unique)
            print(f"    Gen {generation + 1:3d}/{generations} | "
                  f"Fitness: {fitness_avg:.5f} | "
                  f"Classes: {n_classes_covered}/{NUM_CLASSES} | "
                  f"Time: {elapsed:.1f}s | "
                  f"Queries: {query_counter:,}")

        # Memory cleanup
        del new_raw
        gc.collect()
        torch.cuda.empty_cache()

    if injection_count > 0:
        print(f"  Historical injections triggered: {injection_count} times")
    print(f"  Total queries: {query_counter:,}")
    return query_counter


# =============================================================================
# 11. Surrogate Training
# =============================================================================

class ExtractedDataset(Dataset):
    """Load extracted BAM data for surrogate training (supports chunked files).

    Uses memory-mapped numpy files to avoid loading all data into RAM.
    """

    def __init__(self, data_dir, file_size=None):
        self.data_dir = data_dir
        from glob import glob as globfn
        input_files = sorted(globfn(os.path.join(data_dir, '*_input.npy')))
        label_files = sorted(globfn(os.path.join(data_dir, '*_labels.npy')))

        # Build cumulative index for O(log n) sample lookup via mmap
        self.input_files = input_files
        self.label_files = label_files
        self.cumulative_sizes = [0]
        for fname in input_files:
            arr = np.load(fname, mmap_mode='r')
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + arr.shape[0])
        self.total_samples = self.cumulative_sizes[-1]

        # LRU cache for open mmap handles (avoid reopening files every sample)
        self._mmap_data = OrderedDict()
        self._mmap_labels = OrderedDict()
        self._mmap_max_open = 256

        print(f"  Loaded {self.total_samples} samples from {len(input_files)} files (mmap)")

    def __len__(self):
        return self.total_samples

    def _get_mmap(self, file_idx):
        """Get mmap handles for a file pair, with LRU eviction."""
        if file_idx in self._mmap_data:
            self._mmap_data.move_to_end(file_idx)
            self._mmap_labels.move_to_end(file_idx)
            return self._mmap_data[file_idx], self._mmap_labels[file_idx]
        # Evict oldest if at capacity
        if len(self._mmap_data) >= self._mmap_max_open:
            oldest = next(iter(self._mmap_data))
            del self._mmap_data[oldest]
            del self._mmap_labels[oldest]
        d = np.load(self.input_files[file_idx], mmap_mode='r')
        l = np.load(self.label_files[file_idx], mmap_mode='r')
        self._mmap_data[file_idx] = d
        self._mmap_labels[file_idx] = l
        return d, l

    def __getitem__(self, idx):
        import bisect
        file_idx = bisect.bisect_right(self.cumulative_sizes, idx) - 1
        sample_idx = idx - self.cumulative_sizes[file_idx]
        data_mmap, labels_mmap = self._get_mmap(file_idx)
        data = np.squeeze(data_mmap[sample_idx]).copy()
        labels = np.squeeze(labels_mmap[sample_idx]).copy()
        if data.dtype == np.float16:
            data = data.astype(np.float32)
        if labels.dtype == np.float16:
            labels = labels.astype(np.float32)
        return torch.from_numpy(data), torch.from_numpy(labels)


def train_surrogate(data_dir, test_loader, n_epochs=20):
    """Train a ResNet-18 surrogate on extracted data and evaluate."""
    dataset = ExtractedDataset(data_dir)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)

    surrogate = ResNet18Surrogate(num_classes=NUM_CLASSES).to(device)
    optimizer = optim.AdamW(surrogate.parameters(), lr=5e-3)
    criterion = nn.MSELoss()
    scaler = torch.amp.GradScaler('cuda', enabled=True)

    best_acc = 0.0
    best_state = None
    epochs_without_improvement = 0
    early_stop_patience = 3

    for epoch in range(n_epochs):
        surrogate.train()
        running_loss = 0.0
        total = 0
        correct = 0

        for inputs, labels in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Handle label format
            try:
                labels = labels.view(-1, NUM_CLASSES).float()
            except RuntimeError:
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                outputs = surrogate(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            _, true_labels = torch.max(labels, 1)
            total += labels.size(0)
            correct += (predicted == true_labels).sum().item()

        gc.collect()
        torch.cuda.empty_cache()

        # Validate
        val_acc = evaluate_model(surrogate, test_loader)
        if val_acc > best_acc + 0.001:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in surrogate.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    Epoch {epoch + 1:2d}/{n_epochs} | "
                  f"Loss: {running_loss / len(dataloader):.4f} | "
                  f"Train Acc: {100 * correct / max(total, 1):.1f}% | "
                  f"Val Acc: {100 * val_acc:.2f}%")

        if epochs_without_improvement >= early_stop_patience:
            print(f"    Early stopping at epoch {epoch + 1} (no improvement for {early_stop_patience} epochs)")
            break

    # Restore best model
    if best_state is not None:
        surrogate.load_state_dict(best_state)
    final_acc = evaluate_model(surrogate, test_loader)
    print(f"  Surrogate final accuracy: {100 * final_acc:.2f}% (best: {100 * best_acc:.2f}%)")

    # Cleanup mmap handles and dataloader
    dataset._mmap_data.clear()
    dataset._mmap_labels.clear()
    del dataloader, dataset
    gc.collect()
    torch.cuda.empty_cache()

    return surrogate, best_acc


# =============================================================================
# 12. ASR Evaluation (PGD Transfer Attack)
# =============================================================================

def evaluate_asr(surrogate, victim, test_loader, eps=8 / 255, n_steps=10, step_size=2 / 255):
    """Evaluate Attack Success Rate via PGD transfer from surrogate to victim."""
    surrogate.eval()
    victim.eval()
    criterion = nn.CrossEntropyLoss()

    total_correct_victim = 0
    total_fooled = 0
    total_tested = 0

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        # Only test on samples the victim classifies correctly
        with torch.no_grad():
            victim_pred = victim(images).argmax(dim=1)
        correct_mask = (victim_pred == labels)
        if correct_mask.sum() == 0:
            continue

        images_correct = images[correct_mask].clone()
        labels_correct = labels[correct_mask]
        total_correct_victim += images_correct.shape[0]

        # PGD attack on surrogate
        adv_images = images_correct.clone().detach().requires_grad_(True)
        for _ in range(n_steps):
            outputs = surrogate(adv_images)
            loss = criterion(outputs, labels_correct)
            loss.backward()
            with torch.no_grad():
                adv_images = adv_images + step_size * adv_images.grad.sign()
                delta = torch.clamp(adv_images - images_correct, min=-eps, max=eps)
                adv_images = torch.clamp(images_correct + delta, min=-3, max=3).detach().requires_grad_(True)

        # Transfer to victim
        with torch.no_grad():
            adv_victim_pred = victim(adv_images).argmax(dim=1)
        total_fooled += (adv_victim_pred != labels_correct).sum().item()
        total_tested += images_correct.shape[0]

        # Limit to ~1000 samples for speed
        if total_tested >= 1000:
            break

    asr = total_fooled / max(total_tested, 1)
    print(f"  ASR: {100 * asr:.2f}% ({total_fooled}/{total_tested} fooled)")
    return asr


# =============================================================================
# 13. Ablation Configurations
# =============================================================================

ABLATION_CONFIGS = {
    1: {'name': 'Baseline (none)', 'use_real_seeding': False, 'use_class_balance': False, 'use_psychedelic': False},
    2: {'name': 'S only (Food Seed)', 'use_real_seeding': True,  'use_class_balance': False, 'use_psychedelic': False},
    3: {'name': 'C only (ClassBal)', 'use_real_seeding': False, 'use_class_balance': True,  'use_psychedelic': False},
    4: {'name': 'T only (Psychedelic)', 'use_real_seeding': False, 'use_class_balance': False, 'use_psychedelic': True},
    5: {'name': 'S+C', 'use_real_seeding': True,  'use_class_balance': True,  'use_psychedelic': False},
    6: {'name': 'S+T', 'use_real_seeding': True,  'use_class_balance': False, 'use_psychedelic': True},
    7: {'name': 'C+T', 'use_real_seeding': False, 'use_class_balance': True,  'use_psychedelic': True},
    8: {'name': 'S+C+T (Full BAM)', 'use_real_seeding': True,  'use_class_balance': True,  'use_psychedelic': True},
}


# =============================================================================
# 14. Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='BAM Feature Ablation Study')
    parser.add_argument('--config', type=int, nargs='+', default=list(range(1, 9)),
                        help='Which configs to run (1-8). Default: all')
    parser.add_argument('--population_size', type=int, default=20000,
                        help='Population size per generation')
    parser.add_argument('--k', type=int, default=6000,
                        help='Top-k selection size')
    parser.add_argument('--generations', type=int, default=40,
                        help='Number of evolutionary generations')
    parser.add_argument('--search_spread', type=int, default=15,
                        help='Search spread for mutations')
    parser.add_argument('--epsilon', type=float, default=0.0005,
                        help='Boundary fitness epsilon')
    parser.add_argument('--surrogate_epochs', type=int, default=20,
                        help='Surrogate training epochs')
    parser.add_argument('--class_balance_weight', type=float, default=15.0,
                        help='Class balance penalty weight')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_dir = RESULTS_DIR / f"ablation_{timestamp}"
    results_dir.mkdir(parents=True, exist_ok=True)
    bam_base_dir = BAM_DATA_DIR / f"ablation_{timestamp}"
    bam_base_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("BAM FEATURE ABLATION STUDY — Food-101 (10 Classes)")
    print("=" * 80)
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Results directory: {results_dir}")
    print(f"Configs to run: {args.config}")
    print(f"Population: {args.population_size}, k: {args.k}, generations: {args.generations}")
    print()

    # Verify victim accuracy once, then free it
    test_loader = get_test_loader()
    victim_model = load_victim_model()
    victim_acc = evaluate_model(victim_model, test_loader)
    print(f"  Victim test accuracy: {100 * victim_acc:.2f}%")
    del victim_model
    gc.collect()
    torch.cuda.empty_cache()

    # Results storage
    results = {
        'timestamp': timestamp,
        'victim_accuracy': victim_acc * 100,
        'params': {
            'population_size': args.population_size,
            'k': args.k,
            'generations': args.generations,
            'search_spread': args.search_spread,
            'epsilon': args.epsilon,
            'surrogate_epochs': args.surrogate_epochs,
            'class_balance_weight': args.class_balance_weight,
            'seed': args.seed,
        },
        'configs': {},
    }

    # Run each configuration
    for cfg_id in args.config:
        if cfg_id not in ABLATION_CONFIGS:
            print(f"  Skipping unknown config {cfg_id}")
            continue

        cfg = ABLATION_CONFIGS[cfg_id].copy()
        cfg_name = cfg.pop('name')

        print("\n" + "=" * 80)
        print(f"CONFIG {cfg_id}: {cfg_name}")
        print("=" * 80)

        # Add shared parameters
        cfg.update({
            'population_size': args.population_size,
            'k': args.k,
            'epsilon': args.epsilon,
            'search_spread': args.search_spread,
            'generations': args.generations,
            'class_balance_weight': args.class_balance_weight,
        })

        output_dir = str(bam_base_dir / f"config_{cfg_id}")

        # Re-seed for reproducibility per config
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        # ── Phase 1: BAM extraction (victim on GPU, nothing else) ──
        print(f"\n  [Phase 1] BAM extraction...")
        victim_model = load_victim_model()
        t0 = time.time()
        num_queries = run_bam_extraction(victim_model, cfg, output_dir)
        extraction_time = time.time() - t0
        # Fully unload victim — frees all GPU + CPU memory
        del victim_model
        gc.collect()
        torch.cuda.empty_cache()

        # ── Phase 2: Train surrogate (clean slate, no victim in memory) ──
        print(f"\n  [Phase 2] Training surrogate (ResNet-18) for {args.surrogate_epochs} epochs...")
        t0 = time.time()
        surrogate, surrogate_acc = train_surrogate(output_dir, test_loader, n_epochs=args.surrogate_epochs)
        training_time = time.time() - t0

        # ── Phase 3: ASR evaluation (reload victim, both models on GPU briefly) ──
        print(f"\n  [Phase 3] Evaluating Attack Success Rate (PGD transfer)...")
        victim_model = load_victim_model()
        asr = evaluate_asr(surrogate, victim_model, test_loader)
        # Fully unload both
        del victim_model, surrogate
        gc.collect()
        torch.cuda.empty_cache()

        # Record results
        results['configs'][cfg_id] = {
            'name': cfg_name,
            'features': {
                'seeding': cfg['use_real_seeding'],
                'class_balance': cfg['use_class_balance'],
                'psychedelic': cfg['use_psychedelic'],
            },
            'surrogate_accuracy': surrogate_acc * 100,
            'attack_success_rate': asr * 100,
            'num_queries': num_queries,
            'extraction_time_s': extraction_time,
            'training_time_s': training_time,
        }

        print(f"\n  >> Config {cfg_id} ({cfg_name}):")
        print(f"     Surrogate Acc: {surrogate_acc * 100:.2f}% | ASR: {asr * 100:.2f}% | Queries: {num_queries:,}")

        # Incremental save
        json_path = results_dir / "ablation_results.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)

        # Delete generated images to save disk space
        if os.path.isdir(output_dir):
            shutil.rmtree(output_dir)
            print(f"  Cleaned up BAM data: {output_dir}")

    # Final save
    pkl_path = results_dir / "ablation_results.pkl"
    with open(pkl_path, 'wb') as f:
        pickle.dump(results, f)

    # Print summary table
    print("\n" + "=" * 80)
    print("ABLATION STUDY COMPLETE — SUMMARY")
    print("=" * 80)
    print(f"Victim Accuracy: {results['victim_accuracy']:.2f}%")
    print()
    print(f"{'ID':<4} {'Config':<25} {'S':>3} {'C':>3} {'T':>3}  {'Surr Acc':>10} {'ASR':>8} {'Queries':>10} {'Time':>8}")
    print("-" * 80)

    for cfg_id in sorted(results['configs'].keys()):
        r = results['configs'][cfg_id]
        f_s = 'Y' if r['features']['seeding'] else '-'
        f_c = 'Y' if r['features']['class_balance'] else '-'
        f_t = 'Y' if r['features']['psychedelic'] else '-'
        total_time = r['extraction_time_s'] + r['training_time_s']
        print(f"{cfg_id:<4} {r['name']:<25} {f_s:>3} {f_c:>3} {f_t:>3}  "
              f"{r['surrogate_accuracy']:>9.2f}% {r['attack_success_rate']:>7.2f}% "
              f"{r['num_queries']:>10,} {total_time:>7.0f}s")

    print("-" * 80)
    print(f"\nResults saved to: {results_dir}")
    print(f"  JSON: {json_path}")
    print(f"  Pickle: {pkl_path}")

    # Feature importance analysis
    print("\n" + "=" * 80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)

    if len(results['configs']) == 8:
        cfgs = results['configs']
        baseline_acc = cfgs[1]['surrogate_accuracy']
        baseline_asr = cfgs[1]['attack_success_rate']

        print(f"\nBaseline (no features): Acc={baseline_acc:.2f}%, ASR={baseline_asr:.2f}%")
        print()

        # Individual feature contributions (marginal improvement over baseline)
        for fid, fname in [(2, 'Seeding (S)'), (3, 'ClassBalance (C)'), (4, 'Psychedelic (T)')]:
            delta_acc = cfgs[fid]['surrogate_accuracy'] - baseline_acc
            delta_asr = cfgs[fid]['attack_success_rate'] - baseline_asr
            print(f"  {fname:<20}: Acc {delta_acc:+.2f}%, ASR {delta_asr:+.2f}%")

        full_acc = cfgs[8]['surrogate_accuracy']
        full_asr = cfgs[8]['attack_success_rate']
        print(f"\n  Full BAM (S+C+T)     : Acc={full_acc:.2f}% (+{full_acc - baseline_acc:.2f}%), "
              f"ASR={full_asr:.2f}% (+{full_asr - baseline_asr:.2f}%)")

        # Interaction effects
        print("\n  Pairwise interaction effects (vs sum of individuals):")
        for pair_id, pair_name, (a_id, b_id) in [(5, 'S+C', (2, 3)), (6, 'S+T', (2, 4)), (7, 'C+T', (3, 4))]:
            expected_acc = (cfgs[a_id]['surrogate_accuracy'] - baseline_acc) + (cfgs[b_id]['surrogate_accuracy'] - baseline_acc) + baseline_acc
            actual_acc = cfgs[pair_id]['surrogate_accuracy']
            synergy_acc = actual_acc - expected_acc
            print(f"    {pair_name:<6}: Expected={expected_acc:.2f}%, Actual={actual_acc:.2f}%, Synergy={synergy_acc:+.2f}%")

    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
