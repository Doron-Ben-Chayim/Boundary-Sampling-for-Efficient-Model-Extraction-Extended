"""
Image Generation with Multi-Armed Bandit and Psychedelic Mutations - PathMNIST Version
Evolutionary algorithm with adaptive mutation strategy selection for maximum exploration

NEW FEATURES:
- Multi-Armed Bandit for adaptive mutation strategy selection
- Psychedelic-style mutations (perlin warp, color shift, swirl, kaleidoscope, etc.)
- One-generation delay reward calculation
- Tracks which samples came from which mutation strategy

Configured for PathMNIST: 128x128 RGB images, 9 classes
Initial population seeded with PCam pathology images
"""

import gc
import os
import random
import time
import warnings
from collections import defaultdict, deque
import psutil
import logging
import sys
from datetime import datetime
import math
import config as repo_config  # repo-root paths (renamed to avoid collision with BAM Config.instance)
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('pathmnist_bandit_generation_debug.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
import torchvision.transforms.functional as TF
from pathlib import Path
import glob
import gzip
from scipy.ndimage import gaussian_filter

# ============================================
# CONFIGURATION - PathMNIST
# ============================================

IMAGE_SIZE = 128  # PathMNIST uses 128x128
NUM_CLASSES = 9  # PathMNIST has 9 tissue classes
NUM_CHANNELS = 3  # PathMNIST is RGB

# PathMNIST normalization (RGB, normalized per channel)
PATHMNIST_MEAN = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
PATHMNIST_STD = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)

class Config:
    instance = {
        'k': 10000,
        'epsilon': 0.0005,
        'population_size': 40000,
        'generations': 50,
        'search_spread': 10,
        'num_of_classes': NUM_CLASSES,
        'genetic_alg_prediction_max_batch_size': 32,
        'data_directory': str(repo_config.GENERATIONS_ROOT),

        # Resume from existing generation
        'resume_from_generation': None,

        # Black-box diversity mode settings
        'use_blackbox_diversity': True,
        'diversity_weight': 0.5,
        'novelty_weight': 0.5,
        'class_balance_weight': 5.0,

        # Multi-Armed Bandit settings
        'use_bandit': True,  # Enable adaptive mutation strategy selection
        'bandit_algorithm': 'ucb',  # 'ucb', 'thompson', or 'epsilon_greedy'
        'bandit_window_size': 5,  # Number of recent generations for reward averaging

        # Storage optimization settings
        'save_mode': 'full',
        'keep_last_n_generations': None,
        'save_chunk_size': 5000,

        # Initial population settings - use PCam dataset
        'use_real_images': True,
        'real_images_path': str(repo_config.PCAM_DIR / 'camelyonpatch_level_2_split_valid_x.h5'),
        'real_images_ratio': 1.0,

        # Memory optimization
        'use_disk_population': True,
        'keep_population_in_ram': False,
        'use_gpu_storage': True,
        'imagenet_batch_size': 500,
    }

# ============================================
# NORMALIZATION FUNCTIONS
# ============================================

def normalize_for_model(img):
    """Normalize RGB image for model input."""
    img = torch.clamp(img, 0, 1)
    normalized = (img - PATHMNIST_MEAN.to(img.device)) / PATHMNIST_STD.to(img.device)
    return normalized

def denormalize_from_model(img):
    """Denormalize from model space back to [0,1]."""
    denorm = img * PATHMNIST_STD.to(img.device) + PATHMNIST_MEAN.to(img.device)
    return torch.clamp(denorm, 0, 1)

def generate_fourier_noise(shape, beta_range=(1.0, 3.0), device=None):
    """Generate Fourier noise with 1/f^beta spectrum for RGB images (GPU-optimized)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    b, c, h, w = shape
    noise = torch.randn(shape, device=device)

    # Create frequency grid on GPU
    fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(w, device=device).view(1, -1)
    freq = torch.sqrt(fx**2 + fy**2)

    # Apply power law scaling
    beta = torch.empty(1).uniform_(*beta_range).item()
    scale = 1.0 / (freq + 1e-6) ** beta
    scale = scale / scale.max()

    # Apply scaling in frequency domain
    noise_f = torch.fft.fftn(noise, dim=(-2, -1))
    noise_f = noise_f * scale
    noise = torch.fft.ifftn(noise_f, dim=(-2, -1)).real

    # Normalize each channel independently to [0, 1]
    for i in range(b):
        for j in range(c):
            channel = noise[i, j]
            noise[i, j] = (channel - channel.min()) / (channel.max() - channel.min() + 1e-8)

    return noise

# ============================================
# PSYCHEDELIC MUTATION FUNCTIONS
# ============================================

def bilinear_sample(image, x, y):
    """Bilinear interpolation for smooth warping"""
    h, w = image.shape

    x0 = torch.floor(x).long()
    x1 = torch.clamp(x0 + 1, 0, w - 1)
    y0 = torch.floor(y).long()
    y1 = torch.clamp(y0 + 1, 0, h - 1)

    x0 = torch.clamp(x0, 0, w - 1)
    y0 = torch.clamp(y0, 0, h - 1)

    # Interpolation weights
    wx = x - x0.float()
    wy = y - y0.float()

    # Bilinear interpolation
    result = (image[y0, x0] * (1 - wx) * (1 - wy) +
              image[y0, x1] * wx * (1 - wy) +
              image[y1, x0] * (1 - wx) * wy +
              image[y1, x1] * wx * wy)

    return result

def perlin_warp(image, scale=30, strength=20):
    """
    Warp image using Perlin-like noise flow field (smooth psychedelic distortion)
    Creates smooth, flowing deformations like liquid or psychedelic visuals
    """
    _, _, h, w = image.shape
    device = image.device

    # Generate Perlin-like noise using multiple octaves of sine waves
    def generate_perlin_2d(shape, scale, octaves=4):
        noise = torch.zeros(shape, device=device)
        amplitude = 1.0
        frequency = 1.0

        for _ in range(octaves):
            # Random phase for each octave
            phase_x = torch.rand(1, device=device) * 2 * np.pi
            phase_y = torch.rand(1, device=device) * 2 * np.pi

            y = torch.linspace(0, frequency * 2 * np.pi, shape[0], device=device)
            x = torch.linspace(0, frequency * 2 * np.pi, shape[1], device=device)
            yy, xx = torch.meshgrid(y, x, indexing='ij')

            # Multiple sine waves create organic patterns
            octave_noise = (torch.sin(xx + phase_x) * torch.cos(yy + phase_y) +
                           torch.cos(xx * 1.3 + phase_y) * torch.sin(yy * 1.7 + phase_x))

            noise += amplitude * octave_noise
            amplitude *= 0.5
            frequency *= 2.0

        return noise / (noise.abs().max() + 1e-8)

    # Generate flow field (displacement in x and y)
    dx = generate_perlin_2d((h, w), scale=scale) * strength
    dy = generate_perlin_2d((h, w), scale=scale) * strength

    # Create warped coordinates
    y_coords = torch.arange(h, dtype=torch.float32, device=device).view(h, 1).expand(h, w)
    x_coords = torch.arange(w, dtype=torch.float32, device=device).view(1, w).expand(h, w)

    # Apply displacement
    new_y = torch.clamp(y_coords + dy, 0, h - 1)
    new_x = torch.clamp(x_coords + dx, 0, w - 1)

    # Bilinear sampling for smooth warping
    warped = torch.zeros_like(image)
    for c in range(image.shape[1]):
        warped[0, c] = bilinear_sample(image[0, c], new_x, new_y)

    return warped

def rgb_to_hsv(rgb):
    """Convert RGB to HSV color space - expects (1, 3, H, W) returns (1, 3, H, W)"""
    r, g, b = rgb[0, 0], rgb[0, 1], rgb[0, 2]

    maxc = torch.max(torch.max(r, g), b)
    minc = torch.min(torch.min(r, g), b)
    v = maxc

    deltac = maxc - minc
    s = deltac / (maxc + 1e-8)

    # Hue calculation
    deltac = torch.where(deltac == 0, torch.ones_like(deltac), deltac)
    rc = (maxc - r) / deltac
    gc = (maxc - g) / deltac
    bc = (maxc - b) / deltac

    h = torch.zeros_like(r)
    h = torch.where((r == maxc), bc - gc, h)
    h = torch.where((g == maxc), 2.0 + rc - bc, h)
    h = torch.where((b == maxc), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0

    # Return with shape (1, 3, H, W)
    return torch.stack([h, s, v], dim=0).unsqueeze(0)

def hsv_to_rgb(hsv):
    """Convert HSV to RGB color space"""
    h, s, v = hsv[0, 0], hsv[0, 1], hsv[0, 2]

    i = (h * 6.0).floor()
    f = (h * 6.0) - i
    i = i.long() % 6

    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = torch.zeros_like(h)
    g = torch.zeros_like(h)
    b = torch.zeros_like(h)

    mask = (i == 0)
    r = torch.where(mask, v, r); g = torch.where(mask, t, g); b = torch.where(mask, p, b)
    mask = (i == 1)
    r = torch.where(mask, q, r); g = torch.where(mask, v, g); b = torch.where(mask, p, b)
    mask = (i == 2)
    r = torch.where(mask, p, r); g = torch.where(mask, v, g); b = torch.where(mask, t, b)
    mask = (i == 3)
    r = torch.where(mask, p, r); g = torch.where(mask, q, g); b = torch.where(mask, v, b)
    mask = (i == 4)
    r = torch.where(mask, t, r); g = torch.where(mask, p, g); b = torch.where(mask, v, b)
    mask = (i == 5)
    r = torch.where(mask, v, r); g = torch.where(mask, p, g); b = torch.where(mask, q, b)

    # Stack and return with shape (1, 3, H, W)
    return torch.stack([r, g, b], dim=0).unsqueeze(0)

def psychedelic_color_shift(image, hue_shift=None, saturation_mult=None):
    """
    Shift colors in HSV space (creates vibrant psychedelic color changes)
    Same shapes but COMPLETELY different colors
    """
    # Convert RGB to HSV
    img_hsv = rgb_to_hsv(image)

    # Hue shift (wraps around color wheel)
    if hue_shift is None:
        hue_shift = random.uniform(-0.5, 0.5)  # -180° to +180°
    img_hsv[:, 0] = (img_hsv[:, 0] + hue_shift) % 1.0

    # Saturation multiplication
    if saturation_mult is None:
        saturation_mult = random.uniform(0.5, 2.0)
    img_hsv[:, 1] = torch.clamp(img_hsv[:, 1] * saturation_mult, 0, 1)

    # Value (brightness) adjustment
    value_shift = random.uniform(0.8, 1.2)
    img_hsv[:, 2] = torch.clamp(img_hsv[:, 2] * value_shift, 0, 1)

    # Convert back to RGB
    return hsv_to_rgb(img_hsv)

def swirl_transform(image, strength=None, center=None):
    """
    Apply swirl/vortex distortion (psychedelic spiral effect)
    Image being sucked into a vortex
    """
    _, _, h, w = image.shape
    device = image.device

    if center is None:
        center_y = random.uniform(0.2, 0.8) * h
        center_x = random.uniform(0.2, 0.8) * w
    else:
        center_y, center_x = center

    if strength is None:
        strength = random.uniform(0.5, 3.0)

    # Create coordinate grids
    y_grid = torch.arange(h, dtype=torch.float32, device=device).view(h, 1).expand(h, w)
    x_grid = torch.arange(w, dtype=torch.float32, device=device).view(1, w).expand(h, w)

    # Calculate polar coordinates
    dy = y_grid - center_y
    dx = x_grid - center_x
    radius = torch.sqrt(dx**2 + dy**2)
    angle = torch.atan2(dy, dx)

    # Apply swirl
    max_radius = torch.sqrt(torch.tensor(h**2 + w**2, dtype=torch.float32, device=device)) / 2
    rotation = strength * (1 - radius / max_radius)
    new_angle = angle + rotation

    # Convert back to Cartesian
    new_x = center_x + radius * torch.cos(new_angle)
    new_y = center_y + radius * torch.sin(new_angle)

    # Clamp and sample
    new_x = torch.clamp(new_x, 0, w - 1)
    new_y = torch.clamp(new_y, 0, h - 1)

    # Bilinear sampling
    result = torch.zeros_like(image)
    for c in range(image.shape[1]):
        result[0, c] = bilinear_sample(image[0, c], new_x, new_y)

    return result

def organic_region_mix(parent1, parent2, num_blobs=5):
    """
    Mix two images using organic blob-shaped regions
    Like psychedelic paint splatters merging
    """
    _, _, h, w = parent1.shape
    device = parent1.device

    # Generate random seed points
    seed_points = []
    for _ in range(num_blobs):
        y = random.randint(0, h - 1)
        x = random.randint(0, w - 1)
        seed_points.append((y, x))

    # Create distance-based blob mask
    y_grid = torch.arange(h, device=device).view(h, 1).expand(h, w).float()
    x_grid = torch.arange(w, device=device).view(1, w).expand(h, w).float()

    mask = torch.zeros(h, w, device=device)

    for i, (sy, sx) in enumerate(seed_points):
        # Distance from seed point
        dist = torch.sqrt((y_grid - sy)**2 + (x_grid - sx)**2)

        # Create smooth blob
        blob_size = random.uniform(h * 0.2, h * 0.5)
        blob = torch.exp(-(dist**2) / (2 * blob_size**2))

        # Randomly assign to parent1 or parent2
        if random.random() > 0.5:
            mask = torch.max(mask, blob)

    # Smooth the mask
    mask_np = mask.cpu().numpy()
    mask_smooth = gaussian_filter(mask_np, sigma=10)
    mask = torch.from_numpy(mask_smooth).to(device)

    # Expand mask to all channels
    mask = mask.unsqueeze(0).unsqueeze(0).expand_as(parent1)

    # Blend
    result = parent1 * mask + parent2 * (1 - mask)
    return result

def kaleidoscope_mutation(image, num_sectors=4):
    """
    Create kaleidoscope effect by reflecting/rotating image sections
    Symmetrical but completely reorganized structure
    """
    _, _, h, w = image.shape
    device = image.device

    result = torch.zeros_like(image)

    center_y, center_x = h // 2, w // 2

    y_grid = torch.arange(h, device=device).view(h, 1).expand(h, w).float() - center_y
    x_grid = torch.arange(w, device=device).view(1, w).expand(h, w).float() - center_x

    # Calculate angle of each pixel from center
    angles = torch.atan2(y_grid, x_grid)

    # Pick a random source sector
    sector_size = 2 * np.pi / num_sectors
    source_sector = random.randint(0, num_sectors - 1)

    # For each target sector, copy from source
    for sector_idx in range(num_sectors):
        sector_start = -np.pi + sector_idx * sector_size
        sector_end = sector_start + sector_size
        sector_mask = (angles >= sector_start) & (angles < sector_end)

        # Calculate rotation
        rotation_angle = (source_sector - sector_idx) * sector_size

        cos_theta = np.cos(rotation_angle)
        sin_theta = np.sin(rotation_angle)

        rotated_y = y_grid * cos_theta - x_grid * sin_theta
        rotated_x = y_grid * sin_theta + x_grid * cos_theta

        src_y = torch.clamp((rotated_y + center_y).long(), 0, h - 1)
        src_x = torch.clamp((rotated_x + center_x).long(), 0, w - 1)

        # Copy pixels
        for c in range(image.shape[1]):
            result[0, c] = torch.where(sector_mask,
                                      image[0, c, src_y, src_x],
                                      result[0, c])

    return result

def spectral_shift(image, rotation_angle=None, scale_factor=None):
    """
    Rotate/scale in frequency domain (creates surreal spectral effects)
    Shifting spatial frequencies
    """
    # Transform to frequency domain
    img_fft = torch.fft.fft2(image, dim=(-2, -1))
    img_fft_shifted = torch.fft.fftshift(img_fft, dim=(-2, -1))

    _, _, h, w = image.shape

    # Shift frequency components randomly
    shift_y = random.randint(-h // 4, h // 4)
    shift_x = random.randint(-w // 4, w // 4)

    img_fft_shifted = torch.roll(img_fft_shifted, shifts=(shift_y, shift_x), dims=(-2, -1))

    # Transform back
    img_fft_unshifted = torch.fft.ifftshift(img_fft_shifted, dim=(-2, -1))
    result = torch.fft.ifft2(img_fft_unshifted, dim=(-2, -1)).real

    return torch.clamp(result, 0, 1)

def smooth_noise_mutation(image, strength=0.05, kernel_size=5):
    """
    Add spatially correlated noise (preserves smoothness)
    """
    noise = torch.randn_like(image) * strength

    # Smooth the noise using Gaussian blur
    noise_np = noise.cpu().numpy()
    noise_smooth = np.zeros_like(noise_np)
    for c in range(noise_np.shape[1]):
        noise_smooth[0, c] = gaussian_filter(noise_np[0, c], sigma=2.0)
    noise_smooth = torch.from_numpy(noise_smooth).to(image.device)

    result = image + noise_smooth
    return torch.clamp(result, 0, 1)

def geometric_mutation(image, max_rotation=15):
    """
    Apply geometric transformations (universal for all images)
    """
    # Random rotation
    if random.random() < 0.5:
        angle = random.uniform(-max_rotation, max_rotation)
        image = TF.rotate(image, angle)

    # Random horizontal flip
    if random.random() < 0.5:
        image = TF.hflip(image)

    # Random vertical flip
    if random.random() < 0.3:
        image = TF.vflip(image)

    # Small random crop and resize
    if random.random() < 0.5:
        _, _, h, w = image.shape
        crop_size = random.uniform(0.9, 1.0)
        ch, cw = int(h * crop_size), int(w * crop_size)
        image = TF.center_crop(image, (ch, cw))
        image = TF.resize(image, (h, w))

    return image

def photometric_jitter(image, brightness=0.2, contrast=0.2):
    """
    Adjust brightness and contrast
    """
    # Brightness adjustment
    brightness_factor = 1.0 + random.uniform(-brightness, brightness)
    result = image * brightness_factor

    # Contrast adjustment
    contrast_factor = 1.0 + random.uniform(-contrast, contrast)
    mean = result.mean(dim=(-2, -1), keepdim=True)
    result = (result - mean) * contrast_factor + mean

    return torch.clamp(result, 0, 1)

def gradient_blend(parent1, parent2):
    """
    Blend two parents with smooth gradient
    """
    _, _, h, w = parent1.shape

    blend_type = random.choice(['horizontal', 'vertical', 'radial', 'diagonal'])

    if blend_type == 'horizontal':
        mask = torch.linspace(0, 1, w, device=parent1.device).view(1, 1, 1, w)
        mask = mask.expand(1, parent1.shape[1], h, w)
    elif blend_type == 'vertical':
        mask = torch.linspace(0, 1, h, device=parent1.device).view(1, 1, h, 1)
        mask = mask.expand(1, parent1.shape[1], h, w)
    elif blend_type == 'radial':
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, h, device=parent1.device),
            torch.linspace(-1, 1, w, device=parent1.device),
            indexing='ij'
        )
        mask = torch.sqrt(x**2 + y**2)
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        mask = mask.unsqueeze(0).unsqueeze(0).expand(1, parent1.shape[1], h, w)
    else:  # diagonal
        y, x = torch.meshgrid(
            torch.linspace(0, 1, h, device=parent1.device),
            torch.linspace(0, 1, w, device=parent1.device),
            indexing='ij'
        )
        mask = (x + y) / 2
        mask = mask.unsqueeze(0).unsqueeze(0).expand(1, parent1.shape[1], h, w)

    result = parent1 * mask + parent2 * (1 - mask)
    return result

# ============================================
# MULTI-ARMED BANDIT
# ============================================

class MutationStrategyBandit:
    """
    Multi-Armed Bandit for adaptive mutation strategy selection

    Tracks performance of each mutation strategy and adapts allocation over time.
    Rewards based on victim confidence, class balance, novelty, and diversity
    """

    def __init__(self, strategy_names, algorithm='ucb', window_size=5):
        self.strategy_names = strategy_names
        self.num_strategies = len(strategy_names)
        self.algorithm = algorithm
        self.window_size = window_size

        # Track rewards per strategy
        self.rewards = defaultdict(lambda: deque(maxlen=window_size))
        self.counts = defaultdict(int)
        self.total_samples = 0

        # For Thompson Sampling
        self.alpha = defaultdict(lambda: 1.0)
        self.beta = defaultdict(lambda: 1.0)

        # Track class distribution
        self.class_distribution_history = []
        self.generation_stats = []

    def select_strategies(self, num_offspring, generation):
        """Select mutation strategies using bandit algorithm"""
        if generation < 3:
            # Warm-up: equal allocation
            allocation = {name: num_offspring // self.num_strategies
                         for name in self.strategy_names}
            remainder = num_offspring - sum(allocation.values())
            for i in range(remainder):
                allocation[self.strategy_names[i]] += 1
            return allocation

        if self.algorithm == 'ucb':
            return self._ucb_select(num_offspring, generation)
        elif self.algorithm == 'thompson':
            return self._thompson_select(num_offspring, generation)
        elif self.algorithm == 'epsilon_greedy':
            return self._epsilon_greedy_select(num_offspring, generation)
        else:
            return self._ucb_select(num_offspring, generation)

    def _ucb_select(self, num_offspring, generation, c=2.0):
        """Upper Confidence Bound selection"""
        ucb_scores = {}
        total_count = sum(self.counts.values()) + 1e-6

        for name in self.strategy_names:
            if self.counts[name] == 0:
                ucb_scores[name] = float('inf')
            else:
                mean_reward = np.mean(self.rewards[name]) if len(self.rewards[name]) > 0 else 0.0
                exploration_bonus = c * np.sqrt(np.log(total_count) / self.counts[name])
                ucb_scores[name] = mean_reward + exploration_bonus

        # Allocate proportionally
        total_score = sum(max(0.0, score) for score in ucb_scores.values() if score != float('inf'))

        allocation = {}
        for name in self.strategy_names:
            if ucb_scores[name] == float('inf'):
                allocation[name] = max(1, num_offspring // (self.num_strategies * 2))
            elif total_score > 0:
                proportion = max(0.0, ucb_scores[name]) / total_score
                allocation[name] = int(proportion * num_offspring)
            else:
                allocation[name] = num_offspring // self.num_strategies

        # Adjust for rounding
        current_total = sum(allocation.values())
        if current_total < num_offspring:
            best_strategy = max(ucb_scores.keys(), key=lambda k: ucb_scores[k] if ucb_scores[k] != float('inf') else -float('inf'))
            allocation[best_strategy] += num_offspring - current_total
        elif current_total > num_offspring:
            worst_strategy = min(ucb_scores.keys(), key=lambda k: ucb_scores[k] if ucb_scores[k] != float('inf') else float('inf'))
            allocation[worst_strategy] = max(0, allocation[worst_strategy] - (current_total - num_offspring))

        return allocation

    def _thompson_select(self, num_offspring, generation):
        """Thompson Sampling using Beta distribution"""
        sampled_values = {}
        for name in self.strategy_names:
            sampled_values[name] = np.random.beta(self.alpha[name], self.beta[name])

        total_value = sum(sampled_values.values())
        allocation = {}
        for name in self.strategy_names:
            proportion = sampled_values[name] / total_value
            allocation[name] = int(proportion * num_offspring)

        # Adjust for rounding
        current_total = sum(allocation.values())
        if current_total < num_offspring:
            best_strategy = max(sampled_values.keys(), key=lambda k: sampled_values[k])
            allocation[best_strategy] += num_offspring - current_total
        elif current_total > num_offspring:
            worst_strategy = min(sampled_values.keys(), key=lambda k: sampled_values[k])
            allocation[worst_strategy] -= current_total - num_offspring

        return allocation

    def _epsilon_greedy_select(self, num_offspring, generation, epsilon=0.2):
        """Epsilon-Greedy selection"""
        epsilon_decay = max(0.05, epsilon * (1 - generation / 100))

        mean_rewards = {}
        for name in self.strategy_names:
            if len(self.rewards[name]) > 0:
                mean_rewards[name] = np.mean(self.rewards[name])
            else:
                mean_rewards[name] = 0.0

        allocation = {name: 0 for name in self.strategy_names}

        # Exploration
        explore_samples = int(num_offspring * epsilon_decay)
        for _ in range(explore_samples):
            random_strategy = np.random.choice(self.strategy_names)
            allocation[random_strategy] += 1

        # Exploitation
        exploit_samples = num_offspring - explore_samples
        best_strategies = sorted(mean_rewards.keys(), key=lambda k: mean_rewards[k], reverse=True)

        for i in range(exploit_samples):
            strategy_idx = i % min(3, self.num_strategies)
            allocation[best_strategies[strategy_idx]] += 1

        return allocation

    def update_rewards(self, strategy_name, samples_generated, victim_predictions,
                      predicted_classes, generation, class_distribution):
        """Update rewards for a strategy based on quality of generated samples"""
        if samples_generated == 0:
            return

        rewards_components = {}

        # 1. Confidence reward
        if victim_predictions is not None:
            probs = torch.softmax(victim_predictions, dim=1)
            max_probs = probs.max(dim=1)[0]
            mean_confidence = max_probs.mean().item()
            confidence_reward = (mean_confidence - 0.5) / 0.5
            confidence_reward = max(0.0, min(1.0, confidence_reward))
            rewards_components['confidence'] = confidence_reward
        else:
            rewards_components['confidence'] = 0.0

        # 2. Class balance reward
        if predicted_classes is not None and class_distribution is not None:
            num_classes = len(class_distribution)
            ideal_count = sum(class_distribution.values()) / num_classes if num_classes > 0 else 1

            balance_scores = []
            for cls in predicted_classes:
                current_count = class_distribution.get(cls, 0)
                if current_count < ideal_count:
                    balance_scores.append(1.0 - current_count / (ideal_count + 1e-6))
                else:
                    balance_scores.append(0.0)

            balance_reward = np.mean(balance_scores) if len(balance_scores) > 0 else 0.0
            rewards_components['class_balance'] = balance_reward
        else:
            rewards_components['class_balance'] = 0.0

        # 3. Diversity reward
        if predicted_classes is not None and len(predicted_classes) > 1:
            unique, counts = np.unique(predicted_classes, return_counts=True)
            probs_dist = counts / counts.sum()
            entropy = -np.sum(probs_dist * np.log(probs_dist + 1e-10))
            max_entropy = np.log(len(unique))
            diversity_reward = entropy / (max_entropy + 1e-10) if max_entropy > 0 else 0.0
            rewards_components['diversity'] = diversity_reward
        else:
            rewards_components['diversity'] = 0.0

        # 4. Novelty reward
        if victim_predictions is not None:
            probs = torch.softmax(victim_predictions, dim=1)
            max_probs = probs.max(dim=1)[0]
            confidence_variance = max_probs.std().item()
            novelty_reward = min(1.0, confidence_variance * 2)
            rewards_components['novelty'] = novelty_reward
        else:
            rewards_components['novelty'] = 0.0

        # Combined reward (weighted)
        weights = {
            'confidence': 0.4,
            'class_balance': 0.3,
            'diversity': 0.2,
            'novelty': 0.1
        }

        total_reward = sum(rewards_components[key] * weights[key]
                          for key in rewards_components.keys())

        # Update tracking
        self.rewards[strategy_name].append(total_reward)
        self.counts[strategy_name] += samples_generated
        self.total_samples += samples_generated

        # Update Thompson Sampling parameters
        if total_reward > 0.5:
            self.alpha[strategy_name] += samples_generated * (total_reward - 0.5)
        else:
            self.beta[strategy_name] += samples_generated * (0.5 - total_reward)

        self.generation_stats.append({
            'generation': generation,
            'strategy': strategy_name,
            'reward': total_reward,
            'components': rewards_components,
            'samples': samples_generated
        })

    def get_statistics(self):
        """Get current bandit statistics"""
        stats = {
            'strategy_counts': dict(self.counts),
            'mean_rewards': {name: np.mean(self.rewards[name]) if len(self.rewards[name]) > 0 else 0.0
                           for name in self.strategy_names},
            'recent_rewards': {name: list(self.rewards[name])
                             for name in self.strategy_names},
            'total_samples': self.total_samples
        }

        if self.algorithm == 'thompson':
            stats['thompson_params'] = {
                name: {'alpha': self.alpha[name], 'beta': self.beta[name]}
                for name in self.strategy_names
            }

        return stats

    def print_status(self, generation):
        """Print current status of the bandit"""
        print(f"\n{'='*80}")
        print(f"🎰 MULTI-ARMED BANDIT STATUS - Generation {generation}")
        print(f"{'='*80}")
        print(f"Algorithm: {self.algorithm.upper()}")
        print(f"\nStrategy Performance:")
        print(f"{'Strategy':<25} {'Samples':>10} {'Mean Reward':>12} {'Recent':>15}")
        print(f"{'-'*80}")

        stats = self.get_statistics()
        for name in self.strategy_names:
            count = stats['strategy_counts'].get(name, 0)
            mean_reward = stats['mean_rewards'].get(name, 0.0)
            recent = stats['recent_rewards'].get(name, [])
            recent_str = f"{recent[-1]:.3f}" if len(recent) > 0 else "N/A"

            print(f"{name:<25} {count:>10} {mean_reward:>12.3f} {recent_str:>15}")

        print(f"{'='*80}\n")

# ============================================
# ADAPTIVE BANDIT MUTATION
# ============================================

def adaptive_bandit_mutation(top_k_population, population_size, search_spread,
                            generation, max_generations, strategy_allocation):
    """
    Apply mutations according to bandit-allocated strategy mix

    Returns:
        new_population: List of all samples
        strategy_sample_map: Dict mapping strategy_name -> list of sample indices
    """
    new_population = [x[0] for x in top_k_population]
    n_parents = len(new_population)
    device = new_population[0].device

    offspring = []
    strategy_sample_map = {name: [] for name in strategy_allocation.keys()}

    current_offspring_idx = 0

    for strategy_name, num_samples in strategy_allocation.items():
        if num_samples == 0:
            continue

        for _ in range(num_samples):
            try:
                # Apply mutation strategy
                if strategy_name == 'perlin_warp':
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)
                    child_denorm = perlin_warp(parent_denorm,
                                              scale=random.uniform(20, 50),
                                              strength=random.uniform(10, 40))

                elif strategy_name == 'color_shift':
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)
                    child_denorm = psychedelic_color_shift(parent_denorm)

                elif strategy_name == 'swirl':
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)
                    child_denorm = swirl_transform(parent_denorm,
                                                   strength=random.uniform(0.5, 3.0))

                elif strategy_name == 'organic_mix':
                    p1 = random.choice(new_population)
                    p2 = random.choice(new_population)
                    p1_denorm = denormalize_from_model(p1)
                    p2_denorm = denormalize_from_model(p2)
                    child_denorm = organic_region_mix(p1_denorm, p2_denorm,
                                                      num_blobs=random.randint(3, 8))

                elif strategy_name == 'kaleidoscope':
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)
                    child_denorm = kaleidoscope_mutation(parent_denorm,
                                                         num_sectors=random.choice([3, 4, 6, 8]))

                elif strategy_name == 'spectral_shift':
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)
                    child_denorm = spectral_shift(parent_denorm)

                elif strategy_name == 'smooth_noise':
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)
                    child_denorm = smooth_noise_mutation(parent_denorm, strength=0.05)

                elif strategy_name == 'geometric':
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)
                    child_denorm = geometric_mutation(parent_denorm)

                elif strategy_name == 'photometric':
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)
                    child_denorm = photometric_jitter(parent_denorm, brightness=0.2, contrast=0.2)

                elif strategy_name == 'gradient_blend':
                    p1 = random.choice(new_population)
                    p2 = random.choice(new_population)
                    p1_denorm = denormalize_from_model(p1)
                    p2_denorm = denormalize_from_model(p2)
                    child_denorm = gradient_blend(p1_denorm, p2_denorm)

                else:
                    # Fallback
                    parent = random.choice(new_population)
                    child_denorm = denormalize_from_model(parent)

                child_denorm = torch.clamp(child_denorm, 0, 1)

                # Validate and fix shape - must be (1, 3, H, W)
                expected_shape = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
                if child_denorm.shape != expected_shape:
                    # Try to fix common shape issues
                    if child_denorm.dim() == 3:
                        child_denorm = child_denorm.unsqueeze(0)
                    if child_denorm.shape[1] != 3 and child_denorm.shape[0] == 3:
                        child_denorm = child_denorm.unsqueeze(0)
                    # If still wrong, fall back to parent
                    if child_denorm.shape != expected_shape:
                        logger.warning(f"Shape mismatch in {strategy_name}: got {child_denorm.shape}, expected {expected_shape}. Using parent.")
                        parent = random.choice(new_population)
                        child_denorm = denormalize_from_model(parent)

                child = normalize_for_model(child_denorm)
                offspring.append(child)

                # Track sample index
                sample_idx = n_parents + current_offspring_idx
                strategy_sample_map[strategy_name].append(sample_idx)
                current_offspring_idx += 1

            except Exception as e:
                logger.warning(f"Error in {strategy_name} mutation: {e}")
                # Fallback to simple copy
                parent = random.choice(new_population)
                offspring.append(parent.clone())
                sample_idx = n_parents + current_offspring_idx
                strategy_sample_map[strategy_name].append(sample_idx)
                current_offspring_idx += 1

    final_population = new_population + offspring

    return final_population, strategy_sample_map

# ============================================
# PCAM LOADING AND INITIAL POPULATION
# (Keeping original functions unchanged)
# ============================================

def load_pcam_images(pcam_h5_path, num_images, image_size=128, batch_size=500, use_gpu=True):
    """Load PCam pathology images from HDF5 file and resize for PathMNIST (GPU-optimized)."""
    logger.info("="*80)
    logger.info("ENTERING load_pcam_images()")
    logger.info(f"  Parameters: num_images={num_images}, image_size={image_size}, batch_size={batch_size}")
    logger.info(f"  use_gpu={use_gpu}")
    logger.info("="*80)

    try:
        import h5py
    except ImportError:
        print("ERROR: h5py not installed. Please install with: pip install h5py")
        return None

    device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")

    logger.info(f"Loading PCam images from {pcam_h5_path}...")
    print(f"Loading PCam images from {pcam_h5_path}...")

    try:
        with h5py.File(pcam_h5_path, 'r') as f:
            if 'x' in f:
                dataset = f['x']
            else:
                print(f"ERROR: Could not find 'x' key in HDF5 file. Available keys: {list(f.keys())}")
                return None

            total_available = dataset.shape[0]
            print(f"Found {total_available} PCam images in dataset")
            print(f"PCam image shape: {dataset.shape[1:]}, dtype: {dataset.dtype}")

            if total_available < num_images:
                print(f"WARNING: Only {total_available} images available, sampling with replacement")
                sampled_indices = np.random.choice(total_available, size=num_images, replace=True)
            else:
                sampled_indices = np.random.choice(total_available, size=num_images, replace=False)

            processed_images = []

            print(f"Loading and processing {num_images} PCam RGB images to {image_size}x{image_size}...")

            bytes_per_image = image_size * image_size * 3 * 4
            total_memory_gb = (num_images * bytes_per_image) / (1024**3)
            storage_type = "GPU VRAM" if device.type == "cuda" else "CPU RAM"
            print(f"  Estimated memory for images: {total_memory_gb:.2f} GB in {storage_type}")

            sampled_indices = np.sort(sampled_indices)

            logger.info(f"Starting batch processing of {len(sampled_indices)} images in batches of {batch_size}")
            for batch_start in range(0, len(sampled_indices), batch_size):
                batch_end = min(batch_start + batch_size, len(sampled_indices))
                batch_indices = sampled_indices[batch_start:batch_end]

                logger.info(f"Processing batch {batch_start}-{batch_end} ({len(batch_indices)} images)")

                batch_arrays = []
                for idx in batch_indices:
                    img = dataset[idx]
                    batch_arrays.append(img)

                logger.info(f"  Loaded {len(batch_arrays)} images from HDF5")

                batch_arrays = np.array(batch_arrays, dtype=np.float32) / 255.0
                batch_arrays = batch_arrays.transpose(0, 3, 1, 2)

                logger.info(f"  Resizing batch from {batch_arrays.shape[2:]} to {image_size}x{image_size}...")

                if batch_arrays.shape[2] != image_size or batch_arrays.shape[3] != image_size:
                    try:
                        from PIL import Image
                        resized_batch = []
                        for img_array in batch_arrays:
                            img_hwc = img_array.transpose(1, 2, 0)
                            img_pil = Image.fromarray((img_hwc * 255).astype(np.uint8))
                            img_resized = img_pil.resize((image_size, image_size), Image.BILINEAR)
                            img_array_resized = np.array(img_resized, dtype=np.float32) / 255.0
                            img_array_resized = img_array_resized.transpose(2, 0, 1)
                            resized_batch.append(img_array_resized)
                        batch_arrays = np.array(resized_batch, dtype=np.float32)
                    except Exception as e:
                        print(f"Warning: Resize failed: {e}, using interpolation")
                        batch_tensor = torch.from_numpy(batch_arrays)
                        batch_tensor = torch.nn.functional.interpolate(
                            batch_tensor, size=(image_size, image_size), mode='bilinear', align_corners=False
                        )
                        batch_arrays = batch_tensor.numpy()

                logger.info(f"  Moving batch to {device.type.upper()}...")
                try:
                    batch_stacked = torch.from_numpy(batch_arrays)
                    del batch_arrays
                    batch_stacked = batch_stacked.to(device)
                    normalized_batch = normalize_for_model(batch_stacked)
                    processed_images.append(normalized_batch)

                    del batch_stacked, normalized_batch
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                except Exception as e:
                    print(f"Warning: Batch processing failed: {e}")
                    continue

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if (batch_end) % 1000 == 0 or batch_end == len(sampled_indices):
                    if device.type == "cuda":
                        vram_allocated, _, _ = get_vram_usage_gb()
                        print(f"  Processed {batch_end}/{num_images} images... VRAM: {vram_allocated:.2f}GB")
                    else:
                        process_ram = get_ram_usage_gb()
                        print(f"  Processed {batch_end}/{num_images} images... RAM: {process_ram:.2f}GB")

            logger.info("Finalizing PCam image loading...")
            if len(processed_images) > 0:
                logger.info(f"  Concatenating {len(processed_images)} batches...")
                all_images = torch.cat(processed_images, dim=0)
                del processed_images
                gc.collect()

                logger.info(f"  Splitting concatenated tensor into individual images...")
                final_images = list(torch.split(all_images, 1, dim=0))
                del all_images
                gc.collect()

                logger.info(f"Successfully loaded {len(final_images)} PCam RGB images to {storage_type}")
                print(f"Successfully loaded {len(final_images)} PCam RGB images to {storage_type}")
                return final_images
            else:
                logger.warning(f"No images loaded")
                print(f"No images loaded")
                return []

    except Exception as e:
        print(f"ERROR loading PCam images: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_initial_population(num_images, image_size=128, num_channels=3,
                                use_real_images=False, real_images_path=None, real_images_ratio=1.0,
                                use_gpu=True, batch_size=500):
    """Generate initial population with option to use PCam images (GPU-optimized)."""
    logger.info("="*80)
    logger.info("ENTERING generate_initial_population()")
    logger.info(f"  Parameters: num_images={num_images}, use_real_images={use_real_images}")
    logger.info(f"  real_images_ratio={real_images_ratio}, use_gpu={use_gpu}")
    logger.info("="*80)

    device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")
    data = []

    if use_real_images and real_images_path is not None:
        num_real = int(num_images * real_images_ratio)
        num_synthetic = num_images - num_real

        storage_type = "GPU VRAM" if device.type == "cuda" else "CPU RAM"
        print(f"Generating initial population: {num_real} PCam + {num_synthetic} synthetic = {num_images} total")
        print(f"  Storage location: {storage_type}")

        if device.type == "cuda":
            vram_before, _, _ = get_vram_usage_gb()
            print(f"  VRAM before loading PCam: {vram_before:.2f}GB")
        else:
            ram_before = get_ram_usage_gb()
            print(f"  RAM before loading PCam: {ram_before:.2f}GB")

        if num_real > 0:
            real_data = load_pcam_images(real_images_path, num_real, image_size,
                                            batch_size=batch_size, use_gpu=use_gpu)
            if real_data is not None:
                data.extend(real_data)
                print(f"Added {len(real_data)} PCam images to initial population")

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if device.type == "cuda":
                    vram_after, _, _ = get_vram_usage_gb()
                    print(f"  VRAM after loading PCam: {vram_after:.2f}GB (delta: +{vram_after - vram_before:.2f}GB)")
                else:
                    ram_after = get_ram_usage_gb()
                    print(f"  RAM after loading PCam: {ram_after:.2f}GB (delta: +{ram_after - ram_before:.2f}GB)")
            else:
                num_synthetic = num_images
                print(f"Failed to load PCam images, generating {num_synthetic} synthetic images instead")

        if num_synthetic > 0:
            print(f"Generating {num_synthetic} synthetic RGB images on {device.type.upper()}...")
            synthetic_batch_size = min(500, num_synthetic)

            for batch_start in range(0, num_synthetic, synthetic_batch_size):
                batch_end = min(batch_start + synthetic_batch_size, num_synthetic)

                batch_images = []
                for i in range(batch_start, batch_end):
                    shape = (1, num_channels, image_size, image_size)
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

                    img_normalized = normalize_for_model(img)
                    batch_images.append(img_normalized)
                    del img

                data.extend(batch_images)
                del batch_images
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if batch_end % 1000 == 0 or batch_end == num_synthetic:
                    print(f"  Generated {batch_end}/{num_synthetic} synthetic images...")

            print(f"Added {num_synthetic} synthetic images to initial population")
    else:
        print(f"Generating {num_images} synthetic RGB images for initial population on {device.type.upper()}...")
        synthetic_batch_size = min(500, num_images)

        for batch_start in range(0, num_images, synthetic_batch_size):
            batch_end = min(batch_start + synthetic_batch_size, num_images)

            batch_images = []
            for i in range(batch_start, batch_end):
                shape = (1, num_channels, image_size, image_size)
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

                img_normalized = normalize_for_model(img)
                batch_images.append(img_normalized)
                del img

            data.extend(batch_images)
            del batch_images
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if batch_end % 1000 == 0 or batch_end == num_images:
                print(f"  Generated {batch_end}/{num_images} synthetic images...")

    print(f"Initial population ready: {len(data)} images on {device.type.upper()}")
    return data

# ============================================
# DIVERSITY METRICS (BLACK-BOX)
# (Keeping original functions unchanged)
# ============================================

def compute_image_diversity_penalty(population, sample_rate=0.1):
    """Compute diversity penalty based on image similarity."""
    images = torch.cat([ind[0] for ind in population], dim=0)
    n = len(images)
    device = images.device

    n_samples = max(int(n * sample_rate), 10)
    sample_indices = random.sample(range(n), min(n_samples, n))

    penalties = torch.zeros(n, device=device)

    for i in sample_indices:
        img_i = images[i].view(-1)
        compare_indices = random.sample(range(n), min(20, n))

        for j in compare_indices:
            if i != j:
                img_j = images[j].view(-1)
                distance = torch.norm(img_i - img_j)
                similarity = torch.exp(-distance / 10.0)
                penalties[i] += similarity

    if penalties.max() > 0:
        penalties = penalties / penalties.max()

    return penalties.cpu().tolist()

def compute_prediction_diversity(predictions):
    """Compute diversity in prediction space."""
    probs = torch.softmax(predictions, dim=1)
    epsilon = 1e-10
    entropy = -(probs * torch.log(probs + epsilon)).sum(dim=1)
    mean_pred = probs.mean(dim=0, keepdim=True)
    divergence = torch.norm(probs - mean_pred, dim=1)
    diversity_score = entropy + 0.5 * divergence
    return diversity_score

def compute_novelty_score(population, archive=None, k=10, sample_rate=0.2):
    """Novelty search: reward samples different from archive."""
    if archive is None or len(archive) == 0:
        return torch.ones(len(population)).tolist()

    current_images = torch.cat([ind[0] for ind in population], dim=0)
    archive_images = torch.cat(archive, dim=0)
    device = current_images.device

    n_archive_samples = max(int(len(archive_images) * sample_rate), k + 1)
    sample_indices = torch.randperm(len(archive_images))[:n_archive_samples]
    archive_sampled = archive_images[sample_indices]

    novelty_scores = []
    current_flat = current_images.view(len(current_images), -1)
    archive_flat = archive_sampled.view(len(archive_sampled), -1)

    for img_flat in current_flat:
        distances = torch.norm(archive_flat - img_flat.unsqueeze(0), dim=1)
        k_nearest_dists, _ = torch.topk(distances, min(k, len(distances)), largest=False)
        novelty = k_nearest_dists.mean().item()
        novelty_scores.append(novelty)

    if max(novelty_scores) > 0:
        novelty_scores = [s / max(novelty_scores) for s in novelty_scores]

    return novelty_scores

# ============================================
# FITNESS AND SELECTION
# (Keeping original functions unchanged)
# ============================================

def blackbox_diversity_fitness(population, epsilon, archive=None,
                               diversity_weight=0.3, novelty_weight=0.2,
                               class_balance_weight=0.5):
    """Black-box fitness encouraging boundary exploration, diversity, and class balance."""
    predictions_tensor = torch.cat([ind[1] for ind in population])
    max_probs, predicted_classes = torch.max(predictions_tensor, dim=1)
    device = predictions_tensor.device

    boundary_fitness = torch.clamp(max_probs - epsilon, min=0.0)
    diversity_penalties = compute_image_diversity_penalty(population, sample_rate=0.1)
    diversity_penalties = torch.tensor(diversity_penalties, device=device)
    pred_diversity = compute_prediction_diversity(predictions_tensor)
    novelty_scores = compute_novelty_score(population, archive, k=10)
    novelty_scores = torch.tensor(novelty_scores, device=device)

    # Class balance penalty
    num_classes = predictions_tensor.shape[1]
    class_balance_penalty = torch.zeros_like(boundary_fitness)

    unique_classes, class_counts = torch.unique(predicted_classes, return_counts=True)

    total_samples = len(predicted_classes)
    ideal_count = total_samples / num_classes

    penalty_per_class = torch.zeros(num_classes, device=device)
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

    final_fitness = (boundary_fitness +
                     diversity_weight * diversity_penalties -
                     diversity_weight * pred_diversity * 0.1 -
                     novelty_weight * novelty_scores +
                     class_balance_weight * class_balance_penalty)

    return final_fitness.cpu().tolist(), predicted_classes.cpu().numpy()

def class_targeted_fitness(population, epsilon, target_classes=None, num_classes=9):
    """Original class-targeted fitness."""
    predictions_tensor = torch.cat([ind[1] for ind in population])
    max_probs, predicted_classes = torch.max(predictions_tensor, dim=1)
    boundary_fitness = torch.clamp(max_probs - epsilon, min=0.0)

    if target_classes is not None and len(target_classes) > 0:
        class_bonus = torch.zeros_like(boundary_fitness)
        for target_class in target_classes:
            mask = (predicted_classes == target_class)
            class_bonus[mask] = class_bonus[mask] - 0.3
        boundary_fitness = boundary_fitness + class_bonus

    return boundary_fitness.cpu().tolist(), predicted_classes.cpu().numpy()

def adaptive_class_targeting(generation, num_classes, class_coverage_history):
    """Identify underrepresented classes for targeted sampling."""
    if generation < 5 or not class_coverage_history:
        return None

    latest_counts = class_coverage_history[-1]
    counts = [latest_counts.get(i, 0) for i in range(num_classes)]

    zero_classes = [i for i, count in enumerate(counts) if count == 0]
    if zero_classes:
        return random.sample(zero_classes, min(3, len(zero_classes)))

    median_count = np.median(counts) if counts else 0
    if median_count == 0:
        return None

    underrepresented = [i for i, count in enumerate(counts) if count < median_count * 0.7]
    if len(underrepresented) == 0:
        return None

    return random.sample(underrepresented, min(3, len(underrepresented)))

def multi_stage_selection(population, fitnesses, predicted_classes, k, num_classes):
    """Multi-stage selection ensuring diversity across classes."""
    n = len(population)
    min_per_class = max(1, k // (num_classes * 3))

    class_populations = defaultdict(list)
    for idx in range(n):
        pred_class = predicted_classes[idx]
        class_populations[pred_class].append((idx, fitnesses[idx]))

    selected_indices = set()

    for class_id in range(num_classes):
        if class_id in class_populations:
            class_samples = class_populations[class_id]
            class_samples.sort(key=lambda x: x[1])
            n_select = min(min_per_class, len(class_samples))
            for idx, _ in class_samples[:n_select]:
                selected_indices.add(idx)

    all_samples = [(i, fitnesses[i]) for i in range(n)]
    all_samples.sort(key=lambda x: x[1])

    for idx, _ in all_samples:
        if len(selected_indices) >= k:
            break
        selected_indices.add(idx)

    selected_indices = list(selected_indices)[:k]
    selected_population = [population[idx] for idx in selected_indices]
    return selected_population

# ============================================
# MEMORY MONITORING FUNCTIONS
# (Keeping original functions unchanged)
# ============================================

def get_ram_usage_gb():
    """Get current RAM usage in GB."""
    process = psutil.Process(os.getpid())
    ram_bytes = process.memory_info().rss
    return ram_bytes / (1024 ** 3)

def get_system_ram_gb():
    """Get total system RAM usage in GB."""
    ram = psutil.virtual_memory()
    return ram.used / (1024 ** 3), ram.total / (1024 ** 3)

def get_vram_usage_gb():
    """Get current VRAM usage in GB for all GPUs."""
    if not torch.cuda.is_available():
        return 0.0, 0.0, 0.0

    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)

    total_vram = 0.0
    for i in range(torch.cuda.device_count()):
        total_vram += torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)

    return allocated, reserved, total_vram

def get_cgroup_memory_limit_gb():
    """Get memory limit from cgroup (relevant for SLURM jobs)."""
    try:
        if os.path.exists('/sys/fs/cgroup/memory.max'):
            with open('/sys/fs/cgroup/memory.max', 'r') as f:
                limit = f.read().strip()
                if limit != 'max':
                    return int(limit) / (1024**3)

        if os.path.exists('/sys/fs/cgroup/memory/memory.limit_in_bytes'):
            with open('/sys/fs/cgroup/memory/memory.limit_in_bytes', 'r') as f:
                limit = int(f.read().strip())
                if limit < (1 << 62):
                    return limit / (1024**3)
    except:
        pass
    return None

def print_memory_stats(prefix=""):
    """Print comprehensive memory statistics."""
    process_ram = get_ram_usage_gb()
    system_ram_used, system_ram_total = get_system_ram_gb()

    memory_str = f"{prefix}RAM: Process={process_ram:.2f}GB, System={system_ram_used:.2f}/{system_ram_total:.2f}GB"

    cgroup_limit = get_cgroup_memory_limit_gb()
    if cgroup_limit:
        memory_str += f" [CGroup Limit: {cgroup_limit:.2f}GB]"

    if torch.cuda.is_available():
        vram_allocated, vram_reserved, vram_total = get_vram_usage_gb()
        memory_str += f" | VRAM: Alloc={vram_allocated:.2f}GB, Reserved={vram_reserved:.2f}GB, Total={vram_total:.2f}GB"

    print(memory_str)
    return process_ram, system_ram_used, vram_allocated if torch.cuda.is_available() else 0.0

# ============================================
# HELPER FUNCTIONS (Save/Load)
# (Keeping original functions unchanged)
# ============================================

def save_tensor_list_to_file(tensor_list, file_path, save_mode='full', chunk_size=1000):
    """Save tensor list with configurable compression in chunks."""
    import shutil

    logger.info(f"Saving {len(tensor_list)} samples in chunks of {chunk_size}...")

    num_chunks = (len(tensor_list) + chunk_size - 1) // chunk_size

    for chunk_idx in range(num_chunks):
        start_idx = chunk_idx * chunk_size
        end_idx = min(start_idx + chunk_size, len(tensor_list))
        chunk = tensor_list[start_idx:end_idx]

        logger.info(f"  Saving chunk {chunk_idx + 1}/{num_chunks} (samples {start_idx}-{end_idx})...")

        chunk_file_path = f"{file_path}_chunk{chunk_idx}"

        if save_mode in ['minimal', 'compressed']:
            tensor_array_input = [x[0].detach().cpu().half().numpy() for x in chunk]
            tensor_array_labels = [x[1].detach().cpu().float().half().numpy() if isinstance(x[1], torch.Tensor) else np.array(x[1]) for x in chunk]
        else:
            tensor_array_input = [x[0].detach().cpu().numpy() for x in chunk]
            tensor_array_labels = [x[1].detach().cpu().float().numpy() if isinstance(x[1], torch.Tensor) else np.array(x[1]) for x in chunk]

        if save_mode in ['minimal', 'compressed']:
            temp_input = chunk_file_path + "_input_temp.npy"
            temp_labels = chunk_file_path + "_labels_temp.npy"

            np.save(temp_input, tensor_array_input)
            np.save(temp_labels, tensor_array_labels)

            with open(temp_input, 'rb') as f_in:
                with gzip.open(chunk_file_path + "_input.npy.gz", 'wb', compresslevel=5) as f_out:
                    shutil.copyfileobj(f_in, f_out)

            with open(temp_labels, 'rb') as f_in:
                with gzip.open(chunk_file_path + "_labels.npy.gz", 'wb', compresslevel=5) as f_out:
                    shutil.copyfileobj(f_in, f_out)

            os.remove(temp_input)
            os.remove(temp_labels)
        else:
            np.save(chunk_file_path + "_input", tensor_array_input)
            np.save(chunk_file_path + "_labels", tensor_array_labels)

        del tensor_array_input, tensor_array_labels, chunk
        gc.collect()

    logger.info(f"  Saved all {num_chunks} chunks successfully")

def load_population_from_disk(file_path, save_mode='full', use_gpu=True, batch_size=1000):
    """Load population from disk to GPU/CPU (optimized chunked loading)."""
    device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")

    try:
        import glob as glob_module
        if save_mode in ['minimal', 'compressed']:
            chunk_pattern = file_path + "_chunk*_input.npy.gz"
        else:
            chunk_pattern = file_path + "_chunk*_input.npy"

        chunk_files = glob_module.glob(chunk_pattern)
        if chunk_files:
            import re
            def extract_chunk_num(filepath):
                match = re.search(r'_chunk(\d+)_', filepath)
                return int(match.group(1)) if match else 0
            chunk_files = sorted(chunk_files, key=extract_chunk_num)

        if len(chunk_files) == 0:
            logger.warning(f"No chunk files found for pattern: {chunk_pattern}")
            logger.info("Trying legacy single-file format...")
            if save_mode in ['minimal', 'compressed']:
                if not os.path.exists(file_path + "_input.npy.gz"):
                    return None
                with gzip.open(file_path + "_input.npy.gz", 'rb') as f:
                    inputs_arr = np.load(f, allow_pickle=True)
                with gzip.open(file_path + "_labels.npy.gz", 'rb') as f:
                    labels_arr = np.load(f, allow_pickle=True)
            else:
                if not os.path.exists(file_path + "_input.npy"):
                    return None
                inputs_arr = np.load(file_path + "_input.npy", allow_pickle=True)
                labels_arr = np.load(file_path + "_labels.npy", allow_pickle=True)

            cur_dataset = []
            total_samples = len(inputs_arr)
            logger.info(f"Loading {total_samples} samples from legacy single file...")

            for batch_start in range(0, total_samples, batch_size):
                batch_end = min(batch_start + batch_size, total_samples)

                for i in range(batch_start, batch_end):
                    img_tensor = torch.from_numpy(inputs_arr[i]).float().to(device)
                    if img_tensor.dim() == 3:
                        img_tensor = img_tensor.unsqueeze(0)

                    pred_tensor = torch.from_numpy(labels_arr[i]).float().to(device)
                    if pred_tensor.dim() == 1:
                        pred_tensor = pred_tensor.unsqueeze(0)

                    cur_dataset.append((img_tensor, pred_tensor))

                if batch_end % 5000 == 0 or batch_end == total_samples:
                    print(f"    Loaded {batch_end}/{total_samples} samples to {device.type.upper()}...")

            del inputs_arr, labels_arr
            gc.collect()
            return cur_dataset

        logger.info(f"Found {len(chunk_files)} chunk files, loading in sequence...")
        cur_dataset = []
        total_loaded = 0

        for chunk_idx, chunk_input_file in enumerate(chunk_files):
            if save_mode in ['minimal', 'compressed']:
                chunk_labels_file = chunk_input_file.replace("_input.npy.gz", "_labels.npy.gz")
            else:
                chunk_labels_file = chunk_input_file.replace("_input.npy", "_labels.npy")

            logger.info(f"  Loading chunk {chunk_idx + 1}/{len(chunk_files)}...")

            if save_mode in ['minimal', 'compressed']:
                with gzip.open(chunk_input_file, 'rb') as f:
                    inputs_arr = np.load(f, allow_pickle=True)
                with gzip.open(chunk_labels_file, 'rb') as f:
                    labels_arr = np.load(f, allow_pickle=True)
            else:
                inputs_arr = np.load(chunk_input_file, allow_pickle=True)
                labels_arr = np.load(chunk_labels_file, allow_pickle=True)

            for i in range(len(inputs_arr)):
                img_tensor = torch.from_numpy(inputs_arr[i]).float().to(device)
                if img_tensor.dim() == 3:
                    img_tensor = img_tensor.unsqueeze(0)

                pred_tensor = torch.from_numpy(labels_arr[i]).float().to(device)
                if pred_tensor.dim() == 1:
                    pred_tensor = pred_tensor.unsqueeze(0)

                cur_dataset.append((img_tensor, pred_tensor))

            total_loaded += len(inputs_arr)

            del inputs_arr, labels_arr
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info(f"    Loaded chunk {chunk_idx + 1}, total samples so far: {total_loaded}")

        logger.info(f"Successfully loaded {total_loaded} samples from {len(chunk_files)} chunks")
        return cur_dataset

    except Exception as e:
        logger.error(f"Error loading population from disk: {e}")
        print(f"Error loading population from disk: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================
# MODELS
# ============================================

class ResNet18Victim(nn.Module):
    """ResNet18 model for PathMNIST (9 classes, RGB)."""
    def __init__(self, n_outputs=NUM_CLASSES):
        super(ResNet18Victim, self).__init__()
        self.name = "victim_model"
        self.num_classes = n_outputs

        self.model = models.resnet18(pretrained=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, n_outputs)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(self.device)
        return self.model(x)

# ============================================
# GENETIC ALGORITHM WITH BANDIT
# ============================================

class ImageGenerationGA:
    def __init__(self, model, num_of_classes, model_name, use_blackbox_diversity=False, use_bandit=False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        if torch.cuda.is_available():
            self.model = nn.DataParallel(self.model)

        self.query_counter = 0
        self.avg_fitness = []
        self.num_of_classes = num_of_classes
        self.num_classes_inferred = False
        self.model_name = model_name
        self.class_coverage_history = []

        self.use_blackbox_diversity = use_blackbox_diversity
        self.archive = []
        self.archive_size = 500

        # Bandit
        self.use_bandit = use_bandit
        self.bandit = None

        self.memory_stats = []
        self.peak_ram = 0.0
        self.peak_vram = 0.0

    def generate_population(self, size, generations):
        use_real = Config.instance.get('use_real_images', False)
        real_dir = Config.instance.get('real_images_path', None)
        real_ratio = Config.instance.get('real_images_ratio', 1.0)
        use_gpu = Config.instance.get('use_gpu_storage', True)
        imagenet_batch_size = Config.instance.get('imagenet_batch_size', 500)

        random_data = generate_initial_population(
            size,
            image_size=IMAGE_SIZE,
            num_channels=NUM_CHANNELS,
            use_real_images=use_real,
            real_images_path=real_dir,
            real_images_ratio=real_ratio,
            use_gpu=use_gpu,
            batch_size=imagenet_batch_size,
        )
        population = self.predict_and_create_proxy_dataset(random_data, 0, generations)
        return population

    def predict_and_create_proxy_dataset(self, population, cur_generation, generations):
        """Query the victim in small batches with memory-efficient inference."""
        data_directory = Config.instance["data_directory"]
        population_size = Config.instance["population_size"]
        k = Config.instance["k"]
        search_spread = Config.instance["search_spread"]
        diversity_weight = Config.instance.get("diversity_weight", 0.0)
        novelty_weight = Config.instance.get("novelty_weight", 0.0)
        class_balance_weight = Config.instance.get("class_balance_weight", 0.0)

        if self.use_blackbox_diversity:
            directory = f"{data_directory}/{self.model_name}_{population_size}_k{k}_spread{search_spread}_div{diversity_weight}_nov{novelty_weight}_bal{class_balance_weight}_psychedelic_bandit/{generations}_generations"
        else:
            directory = f"{data_directory}/{self.model_name}_{population_size}_k{k}_spread{search_spread}_psychedelic_bandit/{generations}_generations"
        os.makedirs(directory, exist_ok=True)

        file_path = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{cur_generation}"
        save_mode = Config.instance.get("save_mode", "full")

        # Check if files exist
        import glob as glob_module
        if save_mode in ['minimal', 'compressed']:
            chunk_files = glob_module.glob(file_path + "_chunk*_input.npy.gz")
            legacy_files_exist = (os.path.exists(file_path + "_input.npy.gz") and
                                os.path.exists(file_path + "_labels.npy.gz"))
            files_exist = len(chunk_files) > 0 or legacy_files_exist
        else:
            chunk_files = glob_module.glob(file_path + "_chunk*_input.npy")
            legacy_files_exist = (os.path.exists(file_path + "_input.npy") and
                                os.path.exists(file_path + "_labels.npy"))
            files_exist = len(chunk_files) > 0 or legacy_files_exist

        if files_exist:
            print(f"Generation {cur_generation}: Found existing files, loading instead of regenerating...")

            try:
                use_gpu = Config.instance.get('use_gpu_storage', True)
                cur_dataset = load_population_from_disk(file_path, save_mode=save_mode, use_gpu=use_gpu)

                if cur_dataset is not None:
                    self.query_counter += len(cur_dataset)
                    storage_type = "GPU VRAM" if use_gpu and torch.cuda.is_available() else "CPU RAM"
                    print(f"Successfully loaded {len(cur_dataset)} samples from existing generation {cur_generation} to {storage_type}")

                    if self.use_blackbox_diversity and not self.num_classes_inferred:
                        self.num_of_classes = cur_dataset[0][1].shape[1]
                        self.num_classes_inferred = True
                        print(f"[BLACK-BOX] Inferred number of classes from loaded data: {self.num_of_classes}")

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    return cur_dataset
                else:
                    print(f"Warning: Failed to load existing files")
                    print(f"Regenerating generation {cur_generation}...")

            except Exception as e:
                print(f"Warning: Failed to load existing files: {e}")
                print(f"Regenerating generation {cur_generation}...")

        # Generate new data
        max_batch_size = Config.instance["genetic_alg_prediction_max_batch_size"]
        batch_size = min(max_batch_size, len(population))
        model_prediction_list = []

        print(f"  Querying model with {len(population)} images in batches of {batch_size}...")

        for i in range(0, len(population), batch_size):
            batch = torch.cat(population[i:i + batch_size], dim=0).to(self.device)

            if torch.cuda.is_available():
                with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    batch_prediction = self.model(batch)
            else:
                with torch.inference_mode():
                    batch_prediction = self.model(batch)

            model_prediction_list.append(batch_prediction.detach())
            del batch, batch_prediction

            if (i // batch_size) % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        model_prediction = torch.cat(model_prediction_list, dim=0)
        del model_prediction_list
        gc.collect()

        self.query_counter += model_prediction.shape[0]

        if self.use_blackbox_diversity and not self.num_classes_inferred:
            self.num_of_classes = model_prediction.shape[1]
            self.num_classes_inferred = True
            print(f"[BLACK-BOX] Inferred number of classes: {self.num_of_classes}")

        list_of_confidence = list(torch.split(model_prediction, split_size_or_sections=1, dim=0))
        cur_dataset = [(population[i], list_of_confidence[i]) for i in range(len(list_of_confidence))]

        del list_of_confidence, model_prediction
        gc.collect()

        chunk_size = Config.instance.get('save_chunk_size', 4000)
        save_tensor_list_to_file(cur_dataset, file_path, save_mode=save_mode, chunk_size=chunk_size)

        keep_last_n = Config.instance.get("keep_last_n_generations", None)
        if keep_last_n is not None and cur_generation >= keep_last_n:
            gen_to_delete = cur_generation - keep_last_n
            old_file_pattern = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{gen_to_delete}"

            for ext in ["_input.npy", "_labels.npy", "_input.npy.gz", "_labels.npy.gz"]:
                old_file = old_file_pattern + ext
                if os.path.exists(old_file):
                    os.remove(old_file)

            import glob as glob_module
            chunk_patterns = [
                old_file_pattern + "_chunk*_input.npy",
                old_file_pattern + "_chunk*_labels.npy",
                old_file_pattern + "_chunk*_input.npy.gz",
                old_file_pattern + "_chunk*_labels.npy.gz"
            ]
            for pattern in chunk_patterns:
                for old_chunk_file in glob_module.glob(pattern):
                    if os.path.exists(old_chunk_file):
                        os.remove(old_chunk_file)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return cur_dataset

    def run_genetic_algorithm(self, generations, k, epsilon, population_size, search_spread,
                              diversity_weight=0.3, novelty_weight=0.2):
        """Run genetic algorithm with optional Multi-Armed Bandit"""
        use_disk_population = Config.instance.get('use_disk_population', True)
        keep_population_in_ram = Config.instance.get('keep_population_in_ram', False)
        use_gpu = Config.instance.get('use_gpu_storage', True)
        save_mode = Config.instance.get('save_mode', 'full')
        data_directory = Config.instance["data_directory"]
        class_balance_weight = Config.instance.get('class_balance_weight', 0.0)

        if self.use_blackbox_diversity:
            directory = f"{data_directory}/{self.model_name}_{population_size}_k{k}_spread{search_spread}_div{diversity_weight}_nov{novelty_weight}_bal{class_balance_weight}_psychedelic_bandit/{generations}_generations"
        else:
            directory = f"{data_directory}/{self.model_name}_{population_size}_k{k}_spread{search_spread}_psychedelic_bandit/{generations}_generations"

        storage_strategy = "GPU VRAM" if use_gpu and torch.cuda.is_available() else "CPU RAM"
        if use_disk_population and not keep_population_in_ram:
            storage_strategy = f"Disk-backed (loaded to {storage_strategy} on-demand)"

        print(f"Population storage strategy: {storage_strategy}")
        print(f"Population will be {'kept in memory' if keep_population_in_ram else 'cleared after each generation'}")
        print()

        # Initialize bandit if enabled
        if self.use_bandit:
            strategy_names = ['perlin_warp', 'color_shift', 'swirl', 'organic_mix',
                             'kaleidoscope', 'spectral_shift', 'smooth_noise',
                             'geometric', 'photometric', 'gradient_blend']
            bandit_algorithm = Config.instance.get('bandit_algorithm', 'ucb')
            bandit_window = Config.instance.get('bandit_window_size', 5)

            self.bandit = MutationStrategyBandit(strategy_names, algorithm=bandit_algorithm,
                                                window_size=bandit_window)
            print(f"🎰 Multi-Armed Bandit ENABLED")
            print(f"   Algorithm: {bandit_algorithm.upper()}")
            print(f"   Strategies: {len(strategy_names)}")
            print(f"   Window size: {bandit_window}")
            print()

        # Generate initial population
        population = self.generate_population(population_size, generations)

        if use_disk_population and not keep_population_in_ram:
            print("🗑️  Disk-backed mode: Clearing initial population from memory (saved on disk)")
            del population
            population = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("  Memory cleared. Will reload from disk when needed.\n")

        # Track previous generation's strategy allocation for reward calculation
        prev_strategy_allocation = None
        prev_strategy_sample_indices = None

        for generation in range(generations):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            start_time = time.time()

            # LOAD population from disk if using disk-backed mode
            if use_disk_population and not keep_population_in_ram:
                file_path = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{generation}"
                print(f"📂 Loading generation {generation} from disk...")
                population = load_population_from_disk(file_path, save_mode=save_mode, use_gpu=use_gpu)
                if population is None:
                    print(f"ERROR: Could not load generation {generation} from disk!")
                    break
                print(f"  Loaded {len(population)} samples to {storage_strategy.split('(')[0].strip()}")

                if self.use_blackbox_diversity and not self.num_classes_inferred:
                    self.num_of_classes = population[0][1].shape[1]
                    self.num_classes_inferred = True
                    print(f"[BLACK-BOX] Inferred number of classes from loaded population: {self.num_of_classes}")

            # EXTRACT predictions from population
            predictions_tensor = torch.cat([ind[1] for ind in population])

            # =================================================================
            # UPDATE BANDIT REWARDS (for strategies used in PREVIOUS generation)
            # =================================================================
            if self.use_bandit and prev_strategy_allocation is not None and prev_strategy_sample_indices is not None:
                print(f"\n📊 Calculating rewards for Generation {generation - 1} strategies...")

                _, predicted_classes = torch.max(predictions_tensor, dim=1)
                predicted_classes_np = predicted_classes.cpu().numpy()

                class_counts = defaultdict(int)
                for pred_class in predicted_classes_np:
                    class_counts[pred_class] += 1

                # Calculate rewards for each strategy
                for strategy_name, sample_indices in prev_strategy_sample_indices.items():
                    if len(sample_indices) == 0:
                        continue

                    # Extract predictions for this strategy's samples
                    strategy_predictions = predictions_tensor[sample_indices]
                    strategy_classes = predicted_classes_np[sample_indices]

                    # Update bandit
                    self.bandit.update_rewards(
                        strategy_name=strategy_name,
                        samples_generated=len(sample_indices),
                        victim_predictions=strategy_predictions,
                        predicted_classes=strategy_classes,
                        generation=generation - 1,
                        class_distribution=class_counts
                    )

            # =================================================================
            # CALCULATE FITNESS AND SELECT
            # =================================================================
            if self.use_blackbox_diversity:
                fitnesses, predicted_classes = blackbox_diversity_fitness(
                    population, epsilon, archive=self.archive if len(self.archive) > 0 else None,
                    diversity_weight=diversity_weight, novelty_weight=novelty_weight,
                    class_balance_weight=class_balance_weight
                )
            else:
                target_classes = adaptive_class_targeting(generation, self.num_of_classes, self.class_coverage_history)
                fitnesses, predicted_classes = class_targeted_fitness(
                    population, epsilon, target_classes, self.num_of_classes
                )

            fitness_avg = np.mean(fitnesses)
            self.avg_fitness.append(fitness_avg)

            class_counts = defaultdict(int)
            for pred_class in predicted_classes:
                class_counts[pred_class] += 1
            self.class_coverage_history.append(dict(class_counts))

            top_k_population = multi_stage_selection(population, fitnesses, predicted_classes, k, self.num_of_classes)

            del fitnesses
            gc.collect()

            # Clear full population from memory
            storage_type = "GPU VRAM" if use_gpu and torch.cuda.is_available() else "CPU RAM"
            print(f"  Clearing generation {generation} full population ({len(population)} samples) from {storage_type}, keeping top-{k}...")
            del population
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if self.use_blackbox_diversity:
                device = top_k_population[0][0].device if len(top_k_population) > 0 else self.device
                best_images = [p[0].detach().to(device) for p in top_k_population[:100]]
                self.archive.extend(best_images)
                if len(self.archive) > self.archive_size:
                    self.archive = self.archive[-self.archive_size:]
                del best_images

            # =================================================================
            # BANDIT SELECTS STRATEGY ALLOCATION or use fallback
            # =================================================================
            n_offspring = population_size - len(top_k_population)

            if self.use_bandit:
                strategy_allocation = self.bandit.select_strategies(n_offspring, generation)

                print(f"\n🎰 Bandit Strategy Allocation for Generation {generation + 1}:")
                for strategy, count in sorted(strategy_allocation.items(), key=lambda x: x[1], reverse=True):
                    if count > 0:
                        percentage = (count / n_offspring * 100)
                        print(f"  {strategy:<20}: {count:>4} samples ({percentage:>5.1f}%)")

                # MUTATE using bandit
                new_population, strategy_sample_map = adaptive_bandit_mutation(
                    top_k_population=top_k_population,
                    population_size=population_size,
                    search_spread=search_spread,
                    generation=generation,
                    max_generations=generations,
                    strategy_allocation=strategy_allocation
                )

                prev_strategy_allocation = strategy_allocation
                prev_strategy_sample_indices = strategy_sample_map
            else:
                # Fallback: use simple Fourier/Gaussian mutations
                new_population = []
                for x in top_k_population:
                    new_population.append(x[0])

                base_strength = max(0.05, 1.0 / (search_spread * (1 + generation * 0.1)))

                for _ in range(n_offspring):
                    parent = random.choice(new_population)
                    parent_denorm = denormalize_from_model(parent)

                    if random.random() < 0.5:
                        noise = generate_fourier_noise(parent.shape, beta_range=(1.0, 2.5), device=parent.device)
                        noise = (noise - 0.5) * base_strength * 2
                        child_denorm = parent_denorm + noise
                    else:
                        noise = torch.randn_like(parent_denorm) * base_strength
                        child_denorm = parent_denorm + noise

                    child_denorm = torch.clamp(child_denorm, 0, 1)
                    child = normalize_for_model(child_denorm)
                    new_population.append(child)

            # Clear top_k after mutation
            del top_k_population
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # =================================================================
            # QUERY VICTIM MODEL
            # =================================================================
            population = self.predict_and_create_proxy_dataset(new_population, generation + 1, generations)

            del new_population
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Clear population if disk-backed
            if use_disk_population and not keep_population_in_ram and generation < generations - 1:
                print(f"🗑️  Disk-backed mode: Clearing generation {generation + 1} from {storage_type} (saved on disk)")
                del population
                population = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"  Memory cleared. Will reload next iteration if needed.")

            # Print bandit status
            if self.use_bandit and (generation % 5 == 0 or generation == generations - 1):
                self.bandit.print_status(generation)

            unique_classes = len(class_counts)
            coverage_str = ', '.join([f"{i}:{class_counts.get(i, 0)}" for i in range(self.num_of_classes)])

            total_samples = sum(class_counts.values())
            max_class = max(class_counts, key=class_counts.get) if class_counts else -1
            max_class_pct = (class_counts[max_class] / total_samples * 100) if total_samples > 0 else 0
            min_count = min(class_counts.values()) if class_counts else 0

            finish_time = time.time()
            mode_str = "BlackBox-Diversity" if self.use_blackbox_diversity else f"WhiteBox-ClassTarget"
            print(f"Gen {generation} [{mode_str}]: Fitness={fitness_avg:.4f}, "
                  f"Classes={unique_classes}/{self.num_of_classes} (max:{max_class_pct:.1f}%, min:{min_count}), "
                  f"Archive={len(self.archive)}, Time={finish_time-start_time:.2f}s")
            if generation < 10 or generation % 5 == 0:
                print(f"  Distribution: [{coverage_str}]")

        # Load final generation if needed
        if use_disk_population and not keep_population_in_ram and population is None:
            print("\n📂 Loading final generation from disk for return...")
            file_path = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{generations}"
            population = load_population_from_disk(file_path, save_mode=save_mode, use_gpu=use_gpu)
            if population is not None:
                print(f"  Loaded final generation: {len(population)} samples")

        return population

# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    VICTIM_CKPT_PATH = str(repo_config.CHECKPOINTS_ROOT / 'PathMNIST' / 'pathmnist_resnet18.pth')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print(f"GPU Memory before loading: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("Loading victim model (ResNet18 for PathMNIST)...")
    victim_model = ResNet18Victim(NUM_CLASSES)

    checkpoint = torch.load(VICTIM_CKPT_PATH, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict):
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    try:
        victim_model.model.load_state_dict(state_dict)
    except Exception as e:
        print(f"Warning: strict load_state_dict failed: {e}\nTrying non-strict load_state_dict(..., strict=False)")
        victim_model.model.load_state_dict(state_dict, strict=False)

    victim_model.to(device)
    victim_model.eval()

    print(f"Loaded from: {VICTIM_CKPT_PATH}")
    print(f"Model architecture: ResNet18 (RGB, 9 classes)")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Number of classes: {NUM_CLASSES}")

    config = Config.instance
    k = config["k"]
    epsilon = config["epsilon"]
    population_size = config["population_size"]
    generations = config["generations"]
    search_spread = config["search_spread"]

    print("\n" + "="*60)
    print("STARTING IMAGE GENERATION - PathMNIST with BANDIT + PSYCHEDELIC MUTATIONS")
    print("="*60)
    print(f"Population size: {population_size}")
    print(f"Selection size (k): {k}")
    print(f"Generations: {generations}")
    print(f"Search spread: {search_spread}")
    print(f"Epsilon: {epsilon}")
    print("="*60 + "\n")

    use_blackbox_diversity = config.get("use_blackbox_diversity", False)
    diversity_weight = config.get("diversity_weight", 0.3)
    novelty_weight = config.get("novelty_weight", 0.2)
    class_balance_weight = config.get("class_balance_weight", 0.5)
    use_bandit = config.get("use_bandit", True)

    print(f"Attack mode: {'BLACK-BOX DIVERSITY' if use_blackbox_diversity else 'WHITE-BOX CLASS-TARGETED'}")
    if use_blackbox_diversity:
        print(f"  Diversity weight: {diversity_weight}")
        print(f"  Novelty weight: {novelty_weight}")
        print(f"  Class balance weight: {class_balance_weight}")
    print(f"Multi-Armed Bandit: {'ENABLED' if use_bandit else 'DISABLED'}")
    print("="*60 + "\n")

    num_classes_param = 0 if use_blackbox_diversity else NUM_CLASSES

    ga = ImageGenerationGA(victim_model, num_classes_param, "PathMNIST_ResNet18Surrogate_PCam",
                          use_blackbox_diversity=use_blackbox_diversity, use_bandit=use_bandit)

    mode_str = "BLACK-BOX DIVERSITY" if use_blackbox_diversity else "WHITE-BOX CLASS-TARGETED"
    print(f"Starting evolutionary algorithm ({mode_str} mode with Bandit)...")
    if use_blackbox_diversity:
        print(f"  Diversity weight: {diversity_weight}, Novelty weight: {novelty_weight}, Class balance weight: {class_balance_weight}")
        print(f"  Number of classes: UNKNOWN (will be inferred)")
    else:
        print(f"  Number of classes: {NUM_CLASSES}")

    final_population = ga.run_genetic_algorithm(generations, k, epsilon, population_size, search_spread,
                                                diversity_weight=diversity_weight, novelty_weight=novelty_weight)

    print(f"\nTotal queries: {ga.query_counter}")

    data_directory = config["data_directory"]

    if use_blackbox_diversity:
        output_folder = f"{data_directory}/PathMNIST_ResNet18Surrogate_PCam_{population_size}_k{k}_spread{search_spread}_div{diversity_weight}_nov{novelty_weight}_bal{class_balance_weight}_psychedelic_bandit/{generations}_generations"
    else:
        output_folder = f"{data_directory}/PathMNIST_ResNet18Surrogate_PCam_{population_size}_k{k}_spread{search_spread}_psychedelic_bandit/{generations}_generations"

    print("\n" + "="*60)
    print("IMAGE GENERATION COMPLETE")
    print("="*60)
    print(f"Generated {generations + 1} generations of images")
    print(f"Output directory: {output_folder}")
    print(f"Total queries to victim model: {ga.query_counter}")
    print("="*60)
