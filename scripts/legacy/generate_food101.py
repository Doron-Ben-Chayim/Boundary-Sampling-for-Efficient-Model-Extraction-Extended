"""
Image Generation with Multi-Armed Bandit and Psychedelic Mutations - Food101 10-Class Version
Evolutionary algorithm with adaptive mutation strategy selection for maximum exploration

NEW FEATURES:
- Multi-Armed Bandit for adaptive mutation strategy selection
- Psychedelic-style mutations (perlin warp, color shift, swirl, kaleidoscope, etc.)
- One-generation delay reward calculation
- Tracks which samples came from which mutation strategy

Configured for Food101 10-Class Subset: 512x512 RGB images, 10 classes
Initial population seeded with Food101 10-class sampled images

Selected 10 classes:
- doughnut, french_fries, hamburger, hot_dog, ice_cream
- pancake, pizza, sushi, taco, waffle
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

# Configure logging to show detailed progress
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('food101_10_generation_psychadelic_debug.log'),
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
# CONFIGURATION - Food101 10-Class Subset
# ============================================

IMAGE_SIZE = 512  # Food101 10-class uses 512x512
NUM_CLASSES = 10  # Food101 10-class subset
NUM_CHANNELS = 3  # Food101 is RGB

# Selected 10 classes (for reference)
SELECTED_CLASSES = [
    'doughnut', 'french_fries', 'hamburger', 'hot_dog', 'ice_cream',
    'pancake', 'pizza', 'sushi', 'taco', 'waffle',
]

# ImageNet normalization (standard for pretrained models)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class Config:
    instance = {
        'k': 8000,
        'epsilon': 0.0005,
        'population_size': 20000,
        'generations': 100,
        'search_spread': 20,
        'num_of_classes': NUM_CLASSES,
        'genetic_alg_prediction_max_batch_size': 32,
        'data_directory': str(repo_config.GENERATIONS_ROOT),

        # Resume from existing generation
        'resume_from_generation': None,  # Set to generation number to resume from (e.g., 32 to continue from gen 32)

        # Diversity mode settings (always uses probabilistic vector outputs)
        'diversity_weight': 0.5,  # Penalize similar images (0.1-0.3 recommended)
        'novelty_weight': 0.5,   # Reward novel images different from archive (0.1-0.2 recommended)
        'class_balance_weight': 15.0,  # Penalize over-represented classes (AGGRESSIVE: 15.0 for strong balance enforcement)

        # Multi-Armed Bandit settings
        'use_bandit': True,  # Enable adaptive mutation strategy selection
        'bandit_algorithm': 'ucb',  # 'ucb', 'thompson', or 'epsilon_greedy'
        'bandit_window_size': 5,  # Number of recent generations for reward averaging

        # Multi-path exploration settings
        'enable_multipath': True,  # Enable multi-path exploration with historical injection
        'multipath_dominance_multiplier': 2.0,  # Trigger when class is Nx over expected distribution (e.g., 2x means 5.4% for 37 classes - more aggressive)
        'multipath_minimum_generation': 2,  # Start checking for injection from this generation onwards (need history first)
        'multipath_missing_threshold': 5,  # A class is "missing" if not seen for this many generations
        'multipath_injection_ratio': 0.60,  # Replace this % of top-k with historical samples (0.60 = 60% - more aggressive)
        'multipath_cache_ratio': 0.10,  # Cache this % of k best samples per class (0.05 = 5% of k per class)

        # Storage optimization settings
        'save_mode': 'full',  # 'full', 'compressed', or 'minimal'
        'keep_last_n_generations': None,  # Keep all generations on disk (set to N to keep only last N)
        'save_chunk_size': 200,  # Number of samples per chunk file (reduces memory during save/load)

        # Initial population settings - use ImageNet sampled images
        'use_real_images': True,
        'real_images_dir': str(repo_config.FOOD101_10_DIR),
        'real_images_ratio': 1.0,  # Use 100% real images from Food101 10-class

        # Memory optimization - GPU-first disk-backed population storage
        'use_disk_population': True,  # Store population on disk between generations (for checkpointing)
        'keep_population_in_ram': False,  # Keep full population in GPU VRAM (faster, uses ~75GB)
        'use_gpu_storage': True,  # Load images directly to GPU VRAM (recommended)
        'imagenet_batch_size': 1000,  # Load ImageNet images in batches to GPU
    }

# ============================================
# NORMALIZATION FUNCTIONS
# ============================================

def normalize_for_model(img):
    """Normalize RGB image for model input using ImageNet normalization."""
    img = torch.clamp(img, 0, 1)
    normalized = (img - IMAGENET_MEAN.to(img.device)) / IMAGENET_STD.to(img.device)
    return normalized

def denormalize_from_model(img):
    """Denormalize from model space back to [0,1] using ImageNet normalization."""
    denorm = img * IMAGENET_STD.to(img.device) + IMAGENET_MEAN.to(img.device)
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
# PSYCHEDELIC TRANSFORMATION FUNCTIONS
# ============================================

def bilinear_sample(image, x_coords, y_coords):
    """Bilinear interpolation for smooth sampling"""
    h, w = image.shape
    device = image.device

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

def _load_and_resize_image(args):
    """Helper function for parallel image loading.

    Note: PIL is imported at module level in worker processes via initializer.
    """
    img_path, image_size = args
    try:
        from PIL import Image
        img = Image.open(img_path).convert('RGB')
        img_resized = img.resize((image_size, image_size), Image.BILINEAR)
        # Convert to numpy array instead of tensor to avoid torch multiprocessing issues
        img_array = np.array(img_resized, dtype=np.float32) / 255.0
        # Transpose from HWC to CHW format
        img_array = img_array.transpose(2, 0, 1)
        return img_array
    except Exception as e:
        return None


def load_imagenet_images(imagenet_dir, num_images, image_size=512, batch_size=500, use_gpu=True, num_workers=4):
    """Load ImageNet RGB images and resize for Food101 (GPU-optimized with parallel loading)."""
    from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
    import multiprocessing as mp

    logger.info("="*80)
    logger.info("ENTERING load_imagenet_images()")
    logger.info(f"  Parameters: num_images={num_images}, image_size={image_size}, batch_size={batch_size}")
    logger.info(f"  use_gpu={use_gpu}, num_workers={num_workers}")
    logger.info("="*80)

    device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")

    imagenet_dir = Path(imagenet_dir)
    logger.info(f"Scanning ImageNet images from {imagenet_dir}...")
    print(f"Scanning ImageNet images from {imagenet_dir}...")

    # Support multiple image extensions
    image_extensions = ['*.JPEG', '*.jpeg', '*.jpg', '*.JPG', '*.png', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(Path(imagenet_dir).rglob(ext)))

    if len(image_files) == 0:
        print(f"ERROR: No images found in {imagenet_dir}")
        return None

    print(f"Found {len(image_files)} ImageNet images")

    # Randomly sample required number
    if len(image_files) < num_images:
        print(f"WARNING: Only {len(image_files)} images available, sampling with replacement")
        sampled_paths = random.choices(image_files, k=num_images)
    else:
        sampled_paths = random.sample(image_files, num_images)

    processed_images = []

    print(f"Loading and processing {num_images} ImageNet RGB images to {image_size}x{image_size}...")

    # Estimate memory usage
    bytes_per_image = image_size * image_size * 3 * 4  # float32
    total_memory_gb = (num_images * bytes_per_image) / (1024**3)
    storage_type = "GPU VRAM" if device.type == "cuda" else "CPU RAM"
    print(f"  Estimated memory for images: {total_memory_gb:.2f} GB in {storage_type}")

    # Use ThreadPoolExecutor for I/O-bound image loading (faster than ProcessPool for I/O)
    # CRITICAL: Reduce workers to minimize concurrent memory usage
    actual_workers = min(num_workers, 4)  # Reduced from 8 to 4 to save RAM
    print(f"  Loading using {actual_workers} threads (memory-optimized I/O)...")

    # Process in larger batches with threading (more efficient than multiprocessing for I/O)
    logger.info(f"Starting batch processing of {len(sampled_paths)} images in batches of {batch_size}")
    for batch_start in range(0, len(sampled_paths), batch_size):
        batch_end = min(batch_start + batch_size, len(sampled_paths))
        batch_paths = sampled_paths[batch_start:batch_end]

        logger.info(f"Processing batch {batch_start}-{batch_end} ({len(batch_paths)} images)")

        # Use ThreadPoolExecutor - faster for I/O-bound tasks, no pickling overhead
        with ThreadPoolExecutor(max_workers=actual_workers) as executor:
            batch_arrays = list(executor.map(
                _load_and_resize_image,
                [(str(p), image_size) for p in batch_paths]
            ))

        # Filter out failed images (None values)
        batch_arrays = [arr for arr in batch_arrays if arr is not None]
        logger.info(f"  Loaded {len(batch_arrays)} images successfully from disk")

        if len(batch_arrays) == 0:
            logger.warning(f"  No images loaded in batch {batch_start}-{batch_end}, skipping")
            continue

        # OPTIMIZED: Stack and move entire batch to GPU at once (much faster than one-by-one)
        logger.info(f"  Stacking batch and moving to {device.type.upper()}...")
        try:
            # Convert numpy arrays to tensor and stack
            batch_stacked = torch.from_numpy(np.stack(batch_arrays, axis=0))  # [batch_size, 3, H, W]

            # CRITICAL: Delete numpy arrays immediately to free RAM
            del batch_arrays

            # CRITICAL: Move entire batch to GPU at once
            batch_stacked = batch_stacked.to(device)

            # Normalize and store as single batch tensor (more memory efficient)
            normalized_batch = normalize_for_model(batch_stacked)

            # CRITICAL FIX: Store as single tensor instead of splitting into list
            # This keeps data contiguous in GPU memory and reduces Python overhead
            processed_images.append(normalized_batch)

            del batch_stacked
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"Warning: Batch processing failed: {e}")
            # Fallback: process individually
            try:
                # Re-load batch_arrays if it was deleted
                batch_arrays = [arr for arr in batch_arrays if arr is not None]
                for img_array in batch_arrays:
                    try:
                        img_tensor = torch.from_numpy(img_array).unsqueeze(0).to(device)
                        del img_array  # Free immediately
                        normalized = normalize_for_model(img_tensor)
                        processed_images.append(normalized)
                        del img_tensor, normalized
                    except Exception as e2:
                        continue
            except:
                pass

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (batch_end) % 1000 == 0 or batch_end == len(sampled_paths):
            if device.type == "cuda":
                vram_allocated, _, _ = get_vram_usage_gb()
                print(f"  Processed {batch_end}/{num_images} images... VRAM: {vram_allocated:.2f}GB")
            else:
                process_ram = get_ram_usage_gb()
                print(f"  Processed {batch_end}/{num_images} images... RAM: {process_ram:.2f}GB")

    # MEMORY-OPTIMIZED: Split batches into individual images WITHOUT concatenating first
    # This avoids the 2x memory spike from torch.cat + torch.split
    logger.info("Finalizing ImageNet image loading...")
    if len(processed_images) > 0:
        logger.info(f"  Splitting {len(processed_images)} batches into individual images (memory-optimized)...")
        final_images = []
        for batch_idx, batch in enumerate(processed_images):
            # Split each batch into individual images
            individual_images = list(torch.split(batch, 1, dim=0))
            final_images.extend(individual_images)
            # Free batch memory as we go
            del individual_images
            if batch_idx % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        del processed_images
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(f"Successfully loaded {len(final_images)} ImageNet RGB images to {storage_type}")
        print(f"Successfully loaded {len(final_images)} ImageNet RGB images to {storage_type}")
        return final_images
    else:
        logger.warning(f"No images loaded")
        print(f"No images loaded")
        return []

def generate_initial_population(num_images, image_size=224, num_channels=3,
                                use_real_images=False, real_images_dir=None, real_images_ratio=1.0,
                                use_gpu=True, batch_size=500):
    """Generate initial population with option to use ImageNet images (GPU-optimized)."""
    logger.info("="*80)
    logger.info("ENTERING generate_initial_population()")
    logger.info(f"  Parameters: num_images={num_images}, use_real_images={use_real_images}")
    logger.info(f"  real_images_ratio={real_images_ratio}, use_gpu={use_gpu}")
    logger.info("="*80)

    device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")
    data = []

    if use_real_images and real_images_dir is not None:
        num_real = int(num_images * real_images_ratio)
        num_synthetic = num_images - num_real

        storage_type = "GPU VRAM" if device.type == "cuda" else "CPU RAM"
        print(f"Generating initial population: {num_real} ImageNet + {num_synthetic} synthetic = {num_images} total")
        print(f"  Storage location: {storage_type}")

        # Show memory before loading
        if device.type == "cuda":
            vram_before, _, _ = get_vram_usage_gb()
            print(f"  VRAM before loading ImageNet: {vram_before:.2f}GB")
        else:
            ram_before = get_ram_usage_gb()
            print(f"  RAM before loading ImageNet: {ram_before:.2f}GB")

        if num_real > 0:
            real_data = load_imagenet_images(real_images_dir, num_real, image_size,
                                            batch_size=batch_size, use_gpu=use_gpu)
            if real_data is not None:
                data.extend(real_data)
                print(f"Added {len(real_data)} ImageNet images to initial population")

                # Cleanup and show memory after
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if device.type == "cuda":
                    vram_after, _, _ = get_vram_usage_gb()
                    print(f"  VRAM after loading ImageNet: {vram_after:.2f}GB (delta: +{vram_after - vram_before:.2f}GB)")
                else:
                    ram_after = get_ram_usage_gb()
                    print(f"  RAM after loading ImageNet: {ram_after:.2f}GB (delta: +{ram_after - ram_before:.2f}GB)")
            else:
                num_synthetic = num_images
                print(f"Failed to load ImageNet images, generating {num_synthetic} synthetic images instead")

        if num_synthetic > 0:
            print(f"Generating {num_synthetic} synthetic RGB images on {device.type.upper()}...")
            # CRITICAL FIX: Generate in batches to reduce memory overhead
            synthetic_batch_size = min(500, num_synthetic)

            for batch_start in range(0, num_synthetic, synthetic_batch_size):
                batch_end = min(batch_start + synthetic_batch_size, num_synthetic)
                batch_count = batch_end - batch_start

                # Generate batch at once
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

                # Extend data list with batch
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
        # CRITICAL FIX: Generate in batches to reduce memory overhead
        synthetic_batch_size = min(500, num_images)

        for batch_start in range(0, num_images, synthetic_batch_size):
            batch_end = min(batch_start + synthetic_batch_size, num_images)

            # Generate batch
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
# DIVERSITY METRICS
# ============================================

def compute_image_diversity_penalty(population, sample_rate=0.1):
    """Compute diversity penalty based on image similarity (memory-optimized)."""
    n = len(population)
    device = population[0][0].device

    n_samples = max(int(n * sample_rate), 10)
    sample_indices = random.sample(range(n), min(n_samples, n))

    penalties = torch.zeros(n, device=device)

    for i in sample_indices:
        img_i = population[i][0].reshape(-1)
        compare_indices = random.sample(range(n), min(20, n))

        for j in compare_indices:
            if i != j:
                img_j = population[j][0].reshape(-1)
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
    """Novelty search: reward samples different from archive (memory-optimized)."""
    if archive is None or len(archive) == 0:
        return torch.ones(len(population)).tolist()

    device = population[0][0].device
    n_archive = len(archive)

    # Sample archive indices instead of concatenating all archive images
    n_archive_samples = max(int(n_archive * sample_rate), k + 1)
    archive_sample_indices = random.sample(range(n_archive), min(n_archive_samples, n_archive))

    # Pre-flatten sampled archive images
    archive_flat = torch.stack([archive[i].view(-1) for i in archive_sample_indices], dim=0)

    novelty_scores = []
    for ind in population:
        img_flat = ind[0].view(-1)
        distances = torch.norm(archive_flat - img_flat.unsqueeze(0), dim=1)
        k_nearest_dists, _ = torch.topk(distances, min(k, len(distances)), largest=False)
        novelty = k_nearest_dists.mean().item()
        novelty_scores.append(novelty)

    if max(novelty_scores) > 0:
        novelty_scores = [s / max(novelty_scores) for s in novelty_scores]

    return novelty_scores

# ============================================
# FITNESS AND SELECTION
# ============================================

def diversity_fitness(population, epsilon, archive=None,
                      diversity_weight=0.3, novelty_weight=0.2,
                      class_balance_weight=0.5):
    """Fitness function encouraging boundary exploration, diversity, and class balance.

    Uses probabilistic vector outputs from the model.
    """
    predictions_tensor = torch.cat([ind[1] for ind in population])
    max_probs, predicted_classes = torch.max(predictions_tensor, dim=1)
    device = predictions_tensor.device

    boundary_fitness = torch.clamp(max_probs - epsilon, min=0.0)
    diversity_penalties = compute_image_diversity_penalty(population, sample_rate=0.1)
    diversity_penalties = torch.tensor(diversity_penalties, device=device)
    pred_diversity = compute_prediction_diversity(predictions_tensor)
    novelty_scores = compute_novelty_score(population, archive, k=10)
    novelty_scores = torch.tensor(novelty_scores, device=device)

    # Black-box class balance penalty using only prediction probabilities
    # Penalize samples that predict over-represented classes
    num_classes = predictions_tensor.shape[1]
    class_balance_penalty = torch.zeros_like(boundary_fitness)

    # Count how many samples are predicted for each class (using argmax)
    unique_classes, class_counts = torch.unique(predicted_classes, return_counts=True)

    # Create a penalty map: over-represented classes get higher penalty
    total_samples = len(predicted_classes)
    # Protect against divide-by-zero if num_classes is 0
    ideal_count = total_samples / num_classes if num_classes > 0 else 1.0

    penalty_per_class = torch.zeros(num_classes, device=device)
    for cls_idx, count in zip(unique_classes, class_counts):
        if count > ideal_count:
            # Exponentially penalize over-represented classes
            over_rep_ratio = count.float() / ideal_count if ideal_count > 0 else 1.0
            penalty_per_class[cls_idx] = over_rep_ratio ** 2
        else:
            # Reward under-represented classes (negative penalty)
            under_rep_ratio = ideal_count / (count.float() + 1) if (count.float() + 1) > 0 else 1.0
            penalty_per_class[cls_idx] = -under_rep_ratio * 0.5

    # Apply penalty based on which class each sample predicts
    # Weight the penalty by the confidence (max_prob) - more confident predictions get stronger penalty
    for idx, pred_class in enumerate(predicted_classes):
        confidence = max_probs[idx]
        class_balance_penalty[idx] = penalty_per_class[pred_class] * confidence

    final_fitness = (boundary_fitness +
                     diversity_weight * diversity_penalties -
                     diversity_weight * pred_diversity * 0.1 -
                     novelty_weight * novelty_scores +
                     class_balance_weight * class_balance_penalty)

    return final_fitness.cpu().tolist(), predicted_classes.cpu().numpy()

def multi_stage_selection(population, fitnesses, predicted_classes, k, num_classes):
    """Multi-stage selection ensuring diversity across classes.

    Returns:
        selected_population: List of selected samples
        selected_fitnesses: List of fitness values for selected samples
    """
    n = len(population)
    # Protect against divide-by-zero if num_classes is 0
    min_per_class = max(1, k // (num_classes * 3)) if num_classes > 0 else 1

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
    selected_fitnesses = [fitnesses[idx] for idx in selected_indices]
    return selected_population, selected_fitnesses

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
# MUTATION
# ============================================

def improved_mutation(top_k_population, population_size, search_spread, generation):
    """Mutation operations for RGB images (GPU-optimized)."""
    new_population = [x[0] for x in top_k_population]
    n_offspring = population_size - len(new_population)

    # Determine device from first parent
    device = new_population[0].device if len(new_population) > 0 else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_strength = max(0.05, 1.0 / (search_spread * (1 + generation * 0.1)))
    offspring = []

    n_fourier = int(n_offspring * 0.35)
    n_gaussian = int(n_offspring * 0.25)
    n_crossover = int(n_offspring * 0.20)

    for _ in range(n_fourier):
        parent = random.choice(new_population)
        parent_denorm = denormalize_from_model(parent)
        noise = generate_fourier_noise(parent.shape, beta_range=(1.0, 2.5), device=parent.device)
        noise = (noise - 0.5) * base_strength * 2
        child_denorm = parent_denorm + noise
        child_denorm = torch.clamp(child_denorm, 0, 1)
        child = normalize_for_model(child_denorm)
        offspring.append(child)

    for _ in range(n_gaussian):
        parent = random.choice(new_population)
        parent_denorm = denormalize_from_model(parent)
        noise = torch.randn_like(parent_denorm, device=parent.device) * base_strength
        child_denorm = torch.clamp(parent_denorm + noise, 0, 1)
        child = normalize_for_model(child_denorm)
        offspring.append(child)

    for _ in range(n_crossover):
        p1 = random.choice(new_population)
        p2 = random.choice(new_population)
        p1_denorm = denormalize_from_model(p1)
        p2_denorm = denormalize_from_model(p2)
        alpha = torch.rand(1, device=p1.device).item()
        child_denorm = alpha * p1_denorm + (1 - alpha) * p2_denorm
        child = normalize_for_model(child_denorm)
        offspring.append(child)

    n_remaining = n_offspring - len(offspring)
    for _ in range(n_remaining):
        fresh = generate_fourier_noise((1, NUM_CHANNELS, IMAGE_SIZE, IMAGE_SIZE), device=device)
        fresh_normalized = normalize_for_model(fresh)
        offspring.append(fresh_normalized)

    return new_population + offspring

# ============================================
# MEMORY MONITORING FUNCTIONS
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

    # Get total VRAM across all devices
    total_vram = 0.0
    for i in range(torch.cuda.device_count()):
        total_vram += torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)

    return allocated, reserved, total_vram

def get_cgroup_memory_limit_gb():
    """Get memory limit from cgroup (relevant for SLURM jobs)."""
    try:
        # Try cgroup v2 first
        if os.path.exists('/sys/fs/cgroup/memory.max'):
            with open('/sys/fs/cgroup/memory.max', 'r') as f:
                limit = f.read().strip()
                if limit != 'max':
                    return int(limit) / (1024**3)

        # Try cgroup v1
        if os.path.exists('/sys/fs/cgroup/memory/memory.limit_in_bytes'):
            with open('/sys/fs/cgroup/memory/memory.limit_in_bytes', 'r') as f:
                limit = int(f.read().strip())
                # Check if it's a real limit (not max value)
                if limit < (1 << 62):  # Much less than theoretical max
                    return limit / (1024**3)
    except:
        pass
    return None

def print_memory_stats(prefix=""):
    """Print comprehensive memory statistics."""
    # RAM stats
    process_ram = get_ram_usage_gb()
    system_ram_used, system_ram_total = get_system_ram_gb()

    memory_str = f"{prefix}RAM: Process={process_ram:.2f}GB, System={system_ram_used:.2f}/{system_ram_total:.2f}GB"

    # Check cgroup limit
    cgroup_limit = get_cgroup_memory_limit_gb()
    if cgroup_limit:
        memory_str += f" [CGroup Limit: {cgroup_limit:.2f}GB]"

    # VRAM stats
    if torch.cuda.is_available():
        vram_allocated, vram_reserved, vram_total = get_vram_usage_gb()
        memory_str += f" | VRAM: Alloc={vram_allocated:.2f}GB, Reserved={vram_reserved:.2f}GB, Total={vram_total:.2f}GB"

    print(memory_str)
    return process_ram, system_ram_used, vram_allocated if torch.cuda.is_available() else 0.0

# ============================================
# HELPER FUNCTIONS
# ============================================

def save_tensor_list_to_file(tensor_list, file_path, save_mode='full', chunk_size=1000):
    """Save tensor list with configurable compression in chunks to reduce memory usage.

    Modes:
        - 'full': Save all data as float32, uncompressed
        - 'compressed': Save all data as float16, gzip compressed
        - 'minimal': Same as 'compressed' (saves all data with compression)

    Args:
        chunk_size: Number of samples per chunk file (default: 1000)
    """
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
            # Use float16 and compression
            tensor_array_input = [x[0].detach().float().cpu().half().numpy() for x in chunk]
            tensor_array_labels = [x[1].detach().float().cpu().half().numpy() if isinstance(x[1], torch.Tensor) else np.array(x[1]) for x in chunk]
        else:
            tensor_array_input = [x[0].detach().float().cpu().numpy() for x in chunk]
            tensor_array_labels = [x[1].detach().float().cpu().numpy() if isinstance(x[1], torch.Tensor) else np.array(x[1]) for x in chunk]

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

        # Clear chunk from memory
        del tensor_array_input, tensor_array_labels, chunk
        gc.collect()

    logger.info(f"  Saved all {num_chunks} chunks successfully")


def load_population_from_disk(file_path, save_mode='full', use_gpu=True, batch_size=1000):
    """Load population from disk to GPU/CPU (optimized chunked loading)."""
    device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")

    try:
        # Find all chunk files for this generation
        import glob as glob_module
        if save_mode in ['minimal', 'compressed']:
            chunk_pattern = file_path + "_chunk*_input.npy.gz"
        else:
            chunk_pattern = file_path + "_chunk*_input.npy"

        # Sort chunk files numerically by chunk number
        chunk_files = glob_module.glob(chunk_pattern)
        if chunk_files:
            # Extract chunk numbers and sort
            import re
            def extract_chunk_num(filepath):
                match = re.search(r'_chunk(\d+)_', filepath)
                return int(match.group(1)) if match else 0
            chunk_files = sorted(chunk_files, key=extract_chunk_num)

        if len(chunk_files) == 0:
            logger.warning(f"No chunk files found for pattern: {chunk_pattern}")
            logger.info("Trying legacy single-file format...")
            # Fallback to old single-file format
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

            # Process single file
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

        # Load from chunks
        logger.info(f"Found {len(chunk_files)} chunk files, loading in sequence...")
        cur_dataset = []
        total_loaded = 0

        for chunk_idx, chunk_input_file in enumerate(chunk_files):
            # Derive label file from input file
            if save_mode in ['minimal', 'compressed']:
                chunk_labels_file = chunk_input_file.replace("_input.npy.gz", "_labels.npy.gz")
            else:
                chunk_labels_file = chunk_input_file.replace("_input.npy", "_labels.npy")

            logger.info(f"  Loading chunk {chunk_idx + 1}/{len(chunk_files)}...")

            # Load chunk
            if save_mode in ['minimal', 'compressed']:
                with gzip.open(chunk_input_file, 'rb') as f:
                    inputs_arr = np.load(f, allow_pickle=True)
                with gzip.open(chunk_labels_file, 'rb') as f:
                    labels_arr = np.load(f, allow_pickle=True)
            else:
                inputs_arr = np.load(chunk_input_file, allow_pickle=True)
                labels_arr = np.load(chunk_labels_file, allow_pickle=True)

            # Convert to tensors and move to device
            for i in range(len(inputs_arr)):
                img_tensor = torch.from_numpy(inputs_arr[i]).float().to(device)
                if img_tensor.dim() == 3:
                    img_tensor = img_tensor.unsqueeze(0)

                pred_tensor = torch.from_numpy(labels_arr[i]).float().to(device)
                if pred_tensor.dim() == 1:
                    pred_tensor = pred_tensor.unsqueeze(0)

                cur_dataset.append((img_tensor, pred_tensor))

            total_loaded += len(inputs_arr)

            # Cleanup chunk from memory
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

class ConvNeXtVictim(nn.Module):
    """ConvNeXt model for Food101 10-class subset (10 classes, RGB, 512x512)."""
    def __init__(self, n_outputs=NUM_CLASSES, checkpoint_path=None):
        super(ConvNeXtVictim, self).__init__()
        self.name = "victim_model"
        self.num_classes = n_outputs

        # Load ConvNeXt-Base from timm (same architecture as training)
        import timm
        self.model = timm.create_model('convnext_base', pretrained=False, num_classes=n_outputs)

        # Load checkpoint if provided
        if checkpoint_path is not None:
            print(f"Loading checkpoint from: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            if 'model' in checkpoint:
                self.model.load_state_dict(checkpoint['model'])
            elif 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            print("Checkpoint loaded successfully!")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(self.device)
        return self.model(x)

# ============================================
# GENERATION MEMORY - MULTI-PATH EXPLORATION
# ============================================

class GenerationMemory:
    """
    Memory brain that tracks class statistics and sample quality across generations.
    Enables strategic sampling from historical generations to maintain class diversity
    while preserving focus on decision boundary exploration.
    """

    def __init__(self, num_classes: int, enable_multipath: bool = True):
        """
        Initialize the generation memory brain.

        :param num_classes: Number of classes (can be 0 for black-box mode, will be inferred from predictions)
        :param enable_multipath: Enable multi-path exploration with historical sampling
        """
        self.num_classes = num_classes  # May be 0 initially in black-box mode
        self.enable_multipath = enable_multipath

        # Track statistics for each generation
        self.generation_stats = {}

        # Track which classes appeared in which generations
        self.class_generation_map = defaultdict(list)

        # Track last appearance of each class
        self.class_last_seen = {}

        # Track best generation for each class (lowest avg fitness)
        self.class_best_generation = {}

        # Configuration - read from Config if available (no magic numbers!)
        self.minimum_generation = Config.instance.get('multipath_minimum_generation', 3)
        self.missing_class_threshold = Config.instance.get('multipath_missing_threshold', 5)
        self.dominance_multiplier = Config.instance.get('multipath_dominance_multiplier', 3.0)
        self.injection_ratio = Config.instance.get('multipath_injection_ratio', 0.10)
        self.fitness_percentile_threshold = 0.20  # Only inject samples from top 20% fitness

        # k and cache size will be set later in run_genetic_algorithm
        self.k = None
        self.cache_ratio = None
        self.samples_per_class_cache = None

    def record_generation(self, generation: int, population, fitnesses, file_path: str):
        """
        Record statistics for a generation.

        :param generation: Generation number
        :param population: Population with (input, prediction) tuples
        :param fitnesses: Fitness values for each sample
        :param file_path: Path where generation is saved on disk
        """
        if not self.enable_multipath:
            return

        # Extract predictions and compute statistics
        predictions = torch.cat([item[1] for item in population], dim=0)

        # Infer num_classes from predictions if not set (black-box mode)
        if self.num_classes == 0 and predictions.shape[1] > 0:
            self.num_classes = predictions.shape[1]
            print(f"🔍 GenerationMemory: Inferred {self.num_classes} classes from prediction tensor")
        predicted_classes = torch.argmax(predictions, dim=1).cpu().numpy()
        max_probs = torch.max(predictions, dim=1)[0].float().cpu().numpy()  # Convert bfloat16 to float32

        # Track class statistics
        class_stats = {}
        for class_id in range(self.num_classes):
            class_mask = predicted_classes == class_id
            class_count = np.sum(class_mask)

            if class_count > 0:
                # Get indices of samples for this class
                class_indices = np.where(class_mask)[0].tolist()

                # Get fitness values for this class
                class_fitnesses = [fitnesses[i] for i in class_indices]

                # Sort by fitness (lower is better) and keep top samples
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

                # Update tracking
                self.class_generation_map[class_id].append(generation)
                self.class_last_seen[class_id] = generation

                # Update best generation for this class
                avg_fitness = class_stats[class_id]['avg_fitness']
                if class_id not in self.class_best_generation or avg_fitness < self.class_best_generation[class_id][1]:
                    self.class_best_generation[class_id] = (generation, avg_fitness)

        # Store generation metadata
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
        """
        Save a compact cache of best samples per class for fast loading during injection.
        This avoids loading all 20 chunks (20,000 samples) just to extract a few hundred samples.
        """
        try:
            cache_path = file_path + "_best_per_class.pt"
            best_samples_dict = {}

            # For each class, save only the top samples (not all 20,000!)
            # Number saved scales with k (e.g., k=6000, cache_ratio=0.05 → 300 per class)
            max_to_save = self.samples_per_class_cache if self.samples_per_class_cache is not None else 500
            for class_id, stats in class_stats.items():
                best_indices = stats['best_sample_indices'][:max_to_save]

                best_samples_list = []
                for idx in best_indices:
                    if idx < len(population):
                        input_tensor, prediction_tensor = population[idx]
                        best_samples_list.append({
                            'input': input_tensor.cpu(),  # Move to CPU for storage
                            'prediction': prediction_tensor.cpu(),
                            'fitness': stats['avg_fitness']
                        })

                if len(best_samples_list) > 0:
                    best_samples_dict[class_id] = best_samples_list

            # Save as a single compact file
            torch.save(best_samples_dict, cache_path)

        except Exception as e:
            print(f"⚠️  Warning: Failed to save best samples cache for generation {generation}: {e}")

    def detect_class_dominance(self, generation: int, population):
        """
        Detect if certain classes dominate and identify underrepresented classes.

        :param generation: Current generation number
        :param population: Current population
        :return: Dictionary with dominance analysis
        """
        # Analyze current population
        predictions = torch.cat([item[1] for item in population], dim=0)

        # Infer num_classes from predictions if not set (black-box mode)
        if self.num_classes == 0 and predictions.shape[1] > 0:
            self.num_classes = predictions.shape[1]
            print(f"🔍 GenerationMemory: Inferred {self.num_classes} classes from prediction tensor")

        # Check #0: Safety check - num_classes must be valid
        if self.num_classes <= 0:
            return {'should_inject': False, 'reason': f'Invalid num_classes={self.num_classes} (multipath requires known class count)', 'missing_classes': []}

        # Check #1: Don't check for injection until we have enough history
        if not self.enable_multipath or generation < self.minimum_generation:
            return {'should_inject': False, 'reason': f'Too early (gen {generation} < {self.minimum_generation}) or multipath disabled', 'missing_classes': []}

        predicted_classes = torch.argmax(predictions, dim=1).cpu().numpy()

        class_counts = defaultdict(int)
        for cls in predicted_classes:
            class_counts[cls] += 1

        total_samples = len(predicted_classes)

        # Check for dominance using relative threshold (N times expected distribution)
        max_class = max(class_counts, key=class_counts.get) if class_counts else -1
        max_class_ratio = class_counts[max_class] / total_samples if total_samples > 0 else 0

        # Calculate expected distribution and dominance threshold
        expected_ratio = 1.0 / self.num_classes  # For 37 classes: 2.7%
        dominance_threshold = expected_ratio * self.dominance_multiplier  # For 3x: 8.1%
        expected_count = total_samples / self.num_classes if self.num_classes > 0 else 0

        # Debug: Print class count information for generation 3+
        if generation >= 3:
            print(f"🔍 [DEBUG] Gen {generation} - num_classes={self.num_classes}, expected_count={expected_count:.1f}, dominance_threshold={dominance_threshold:.2%}")

        # Find underrepresented classes based on CURRENT generation only
        # This focuses on helping boost underrepresented classes, not recovering missing ones
        underrepresented_classes = []
        overrepresented_classes = []

        for class_id in range(self.num_classes):
            current_count = class_counts.get(class_id, 0)

            # Check if underrepresented (less than 70% of expected count in current gen - more aggressive)
            if current_count < expected_count * 0.7:
                underrepresented_classes.append(class_id)
            # Track overrepresented classes (more than 2x expected)
            elif current_count > expected_count * 2.0:
                overrepresented_classes.append(class_id)

        # Identify ALL overbalanced classes that exceed the dominance threshold
        dominant_classes = []
        dominant_class_info = []
        for class_id in overrepresented_classes:
            class_ratio = class_counts[class_id] / total_samples
            class_over_rep = class_ratio / expected_ratio if expected_ratio > 0 else 0

            # Only consider it dominant if it exceeds the threshold
            if class_ratio > dominance_threshold:
                dominant_classes.append(class_id)
                dominant_class_info.append({
                    'class_id': class_id,
                    'ratio': class_ratio,
                    'count': class_counts[class_id],
                    'over_representation': class_over_rep
                })

        # Sort by over-representation (most dominant first)
        dominant_class_info.sort(key=lambda x: x['over_representation'], reverse=True)

        # Calculate aggregate dominance level (weighted average of all dominant classes)
        if len(dominant_classes) > 0:
            total_dominant_samples = sum([info['count'] for info in dominant_class_info])
            aggregate_over_rep = sum([info['over_representation'] * info['count'] for info in dominant_class_info]) / total_dominant_samples
        else:
            aggregate_over_rep = 0

        # Debug: Print underrepresented/overrepresented info for generation 3+
        if generation >= 3:
            print(f"🔍 [DEBUG] Gen {generation} - Found {len(underrepresented_classes)} underrepresented, {len(dominant_classes)} dominant classes")
            if len(dominant_classes) > 0:
                top_3 = dominant_class_info[:3]
                top_3_str = [(x['class_id'], f"{x['ratio']:.1%}") for x in top_3]
                print(f"🔍 [DEBUG] Gen {generation} - Top dominant: {top_3_str}")

        # Determine if injection is needed: ANY dominant class AND underrepresented classes exist
        should_inject = (len(dominant_classes) > 0 and len(underrepresented_classes) > 0)

        # Build reason string with multiple dominant classes
        if len(dominant_classes) > 0:
            if len(dominant_classes) == 1:
                reason = f"Class {dominant_classes[0]}: {dominant_class_info[0]['ratio']:.1%} ({dominant_class_info[0]['over_representation']:.1f}x over), Underrepresented: {len(underrepresented_classes)} classes"
            else:
                top_class = dominant_class_info[0]
                reason = f"{len(dominant_classes)} dominant classes (top: Class {top_class['class_id']} at {top_class['ratio']:.1%}, {top_class['over_representation']:.1f}x over), Underrepresented: {len(underrepresented_classes)} classes"
        else:
            reason = f"No dominant classes, Underrepresented: {len(underrepresented_classes)} classes"

        return {
            'should_inject': should_inject,
            'dominant_classes': dominant_classes,  # List of all dominant class IDs
            'dominant_class_info': dominant_class_info,  # Detailed info for each
            'dominant_class': int(max_class),  # Keep for backward compat (most dominant)
            'dominant_ratio': float(max_class_ratio),
            'expected_ratio': float(expected_ratio),
            'dominance_threshold': float(dominance_threshold),
            'over_representation': float(aggregate_over_rep),  # Aggregate across all dominant
            'missing_classes': underrepresented_classes,
            'unique_classes_now': len(class_counts),
            'reason': reason
        }

    def get_historical_samples_for_injection(self, target_classes, num_samples: int):
        """
        Load high-quality historical samples for underrepresented classes.

        IMPORTANT: To ensure exploration diversity, we randomly sample from MULTIPLE
        generations where each class appeared, not just the single "best" generation.
        This prevents the algorithm from always injecting the same base images and
        getting stuck in a narrow exploration path.

        :param target_classes: Classes to load samples for
        :param num_samples: Total number of samples to load
        :return: List of (input, prediction, fitness) tuples or None if loading fails
        """
        if not self.enable_multipath or len(target_classes) == 0:
            print(f"   [DEBUG] get_historical_samples: early return - multipath={self.enable_multipath}, target_classes={len(target_classes)}")
            return None

        samples_to_load = []
        samples_per_class = max(1, num_samples // len(target_classes))

        print(f"   [DEBUG] Looking for historical samples: {len(target_classes)} classes, {samples_per_class} per class")
        print(f"   [DEBUG] class_generation_map has {len(self.class_generation_map)} classes tracked")
        print(f"   [DEBUG] generation_stats has {len(self.generation_stats)} generations recorded")

        for class_id in target_classes:
            # Get ALL generations where this class appeared (not just the "best" one)
            available_generations = self.class_generation_map.get(class_id, [])

            if len(available_generations) == 0:
                print(f"   [DEBUG] Class {class_id} has no historical generations - skipping")
                continue

            # Filter to generations that have stats recorded
            valid_generations = [g for g in available_generations if g in self.generation_stats]

            if len(valid_generations) == 0:
                print(f"   [DEBUG] Class {class_id} has no valid generations in stats - skipping")
                continue

            # DIVERSITY: Randomly select from multiple generations, weighted by recency
            # More recent generations get higher weight (they've evolved more)
            max_gen = max(valid_generations) if valid_generations else 1
            weights = [(g / max_gen) ** 0.5 + 0.1 for g in valid_generations]  # sqrt weighting + baseline

            # Sample multiple generations if available (up to 3)
            num_gens_to_sample = min(3, len(valid_generations))
            sampled_generations = random.choices(valid_generations, weights=weights, k=num_gens_to_sample)
            sampled_generations = list(set(sampled_generations))  # Remove duplicates

            # Distribute samples_per_class across the sampled generations
            samples_per_gen = max(1, samples_per_class // len(sampled_generations))

            for gen in sampled_generations:
                gen_stats = self.generation_stats[gen]
                if class_id not in gen_stats['class_stats']:
                    continue

                class_stats = gen_stats['class_stats'][class_id]
                available_indices = class_stats['best_sample_indices']

                # DIVERSITY: Randomly sample indices instead of always taking first N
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
            print(f"   [DEBUG] No samples to load - samples_to_load is empty")
            return None

        # Load samples using cached best-per-class files (FAST!)
        # This avoids loading all 20 chunks per generation
        historical_samples = []
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        use_gpu = Config.instance.get('use_gpu_storage', True)

        # Group samples by generation to minimize file loads
        samples_by_generation = {}
        for sample_info in samples_to_load:
            gen = sample_info['generation']
            if gen not in samples_by_generation:
                samples_by_generation[gen] = []
            samples_by_generation[gen].append(sample_info)

        print(f"   [DEBUG] Loading from {len(samples_by_generation)} unique generations (using cached files)")

        for gen, sample_infos in samples_by_generation.items():
            try:
                # Try to load from cache first (FAST - single file)
                cache_path = sample_infos[0]['file_path'] + "_best_per_class.pt"

                if os.path.exists(cache_path):
                    # Load the compact cache file
                    best_samples_dict = torch.load(cache_path, map_location='cpu')

                    # Extract samples for requested classes
                    for sample_info in sample_infos:
                        class_id = sample_info['class_id']
                        # Fallback if samples_per_class_cache not set yet (early generations)
                        max_samples = self.samples_per_class_cache if self.samples_per_class_cache is not None else 500
                        samples_needed = min(len(sample_info['indices']), max_samples)

                        if class_id in best_samples_dict:
                            class_samples = best_samples_dict[class_id][:samples_needed]

                            for sample in class_samples:
                                input_tensor = sample['input']
                                prediction_tensor = sample['prediction']

                                # Move to GPU if needed
                                if use_gpu and torch.cuda.is_available():
                                    input_tensor = input_tensor.to(device)
                                    prediction_tensor = prediction_tensor.to(device)

                                historical_samples.append((input_tensor, prediction_tensor, sample['fitness']))
                else:
                    print(f"   ⚠️  Cache file not found for generation {gen}, skipping")

            except Exception as e:
                print(f"⚠️  Warning: Failed to load cached samples from generation {gen}: {e}")
                continue

        print(f"   [DEBUG] Loaded {len(historical_samples)} samples from cache files")

        # DIVERSITY: Shuffle the samples to mix classes and generations together
        # This ensures we don't process all samples from one class/generation in sequence
        if len(historical_samples) > 1:
            random.shuffle(historical_samples)

        return historical_samples if len(historical_samples) > 0 else None

    def get_status_report(self, generation: int) -> str:
        """Generate a status report for the memory brain."""
        if not self.enable_multipath:
            return "Multi-path exploration: DISABLED"

        report = [
            f"\n{'='*80}",
            f"🧠 GENERATION MEMORY BRAIN STATUS - Generation {generation}",
            f"{'='*80}",
            f"Tracked generations: {len(self.generation_stats)}",
            f"Classes discovered: {len(self.class_last_seen)}/{self.num_classes}",
            f"\nClass Coverage:",
        ]

        # Show class coverage
        for class_id in range(min(10, self.num_classes)):  # Show first 10 classes
            if class_id in self.class_last_seen:
                last_seen = self.class_last_seen[class_id]
                best_gen, best_fitness = self.class_best_generation.get(class_id, (0, 0))
                gens_since = generation - last_seen
                report.append(f"  Class {class_id:2d}: Last seen gen {last_seen:3d} ({gens_since} ago), Best: gen {best_gen} (fitness={best_fitness:.4f})")
            else:
                report.append(f"  Class {class_id:2d}: Never seen")

        if self.num_classes > 10:
            report.append(f"  ... and {self.num_classes - 10} more classes")

        report.append(f"{'='*80}\n")
        return '\n'.join(report)


# ============================================
# GENETIC ALGORITHM - IMAGE GENERATION ONLY
# ============================================

class ImageGenerationGA:
    def __init__(self, model, num_of_classes, model_name, use_bandit=False, enable_multipath=True):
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

        # Archive for novelty/diversity tracking
        self.archive = []
        self.archive_size = 500

        # Multi-Armed Bandit
        self.use_bandit = use_bandit
        self.bandit = None
        self.strategy_sample_map_history = []

        # Memory tracking
        self.memory_stats = []
        self.peak_ram = 0.0
        self.peak_vram = 0.0

        # Multi-path exploration: Initialize generation memory brain
        self.enable_multipath = enable_multipath
        self.generation_memory = GenerationMemory(num_of_classes, enable_multipath=enable_multipath)
        if enable_multipath:
            print(f"🧠 Multi-path exploration ENABLED - Memory brain initialized for {num_of_classes} classes")

        # Injection statistics
        self.injection_count = 0
        self.total_injected_samples = 0

    def generate_population(self, size, generations):
        use_real = Config.instance.get('use_real_images', False)
        real_dir = Config.instance.get('real_images_dir', None)
        real_ratio = Config.instance.get('real_images_ratio', 1.0)
        use_gpu = Config.instance.get('use_gpu_storage', True)
        imagenet_batch_size = Config.instance.get('imagenet_batch_size', 500)

        # Use iterative balanced sampling for generation 0
        if use_real and real_dir is not None:
            population = self.generate_balanced_initial_population(
                size, generations, real_dir, use_gpu, imagenet_batch_size
            )
        else:
            # Fallback to original method for synthetic images
            random_data = generate_initial_population(
                size,
                image_size=IMAGE_SIZE,
                num_channels=NUM_CHANNELS,
                use_real_images=use_real,
                real_images_dir=real_dir,
                real_images_ratio=real_ratio,
                use_gpu=use_gpu,
                batch_size=imagenet_batch_size,
            )
            population = self.predict_and_create_proxy_dataset(random_data, 0, generations)
        return population

    def generate_balanced_initial_population(self, target_size, generations, real_dir, use_gpu, imagenet_batch_size):
        """
        Iteratively load and query images until each class has at least target_per_class samples.

        Phase 1: Query all images in chunks, save only (file_path, prediction) - lightweight
        Phase 2: Select which samples to keep for balanced distribution
        Phase 3: Load selected images in chunks and save as generation 0
        """
        from pathlib import Path

        print("\n" + "="*70)
        print("BALANCED INITIAL POPULATION SAMPLING (Generation 0)")
        print("="*70)

        data_directory = Config.instance["data_directory"]

        # Scan all available images
        imagenet_dir = Path(real_dir)
        image_extensions = ['*.JPEG', '*.jpeg', '*.jpg', '*.JPG', '*.png', '*.PNG']
        all_image_files = []
        for ext in image_extensions:
            all_image_files.extend(list(imagenet_dir.rglob(ext)))

        total_available = len(all_image_files)
        print(f"Total available images in {real_dir}: {total_available}")

        if total_available == 0:
            print("ERROR: No images found!")
            return []

        # Shuffle to ensure random sampling
        random.shuffle(all_image_files)

        device = torch.device("cuda" if (torch.cuda.is_available() and use_gpu) else "cpu")
        max_batch_size = Config.instance["genetic_alg_prediction_max_batch_size"]

        # Process in smaller chunks to avoid OOM
        chunk_size_images = 200

        # ============================================================
        # PHASE 1: Query all images, store only (file_path, prediction, confidence, class)
        # ============================================================
        print("\n  PHASE 1: Querying all images (storing paths + predictions only)...")

        # Lightweight storage: {class_id: [(file_path, prediction_tensor_cpu, confidence), ...]}
        samples_by_class = defaultdict(list)
        num_classes = None
        target_per_class = None
        total_processed = 0
        image_pointer = 0
        chunk_idx = 0

        while image_pointer < total_available:
            remaining = total_available - image_pointer
            num_to_load = min(chunk_size_images, remaining)

            print(f"\n    Chunk {chunk_idx}: Processing images {image_pointer} to {image_pointer + num_to_load}")

            chunk_paths = all_image_files[image_pointer:image_pointer + num_to_load]
            image_pointer += num_to_load

            # Load and process images
            from concurrent.futures import ThreadPoolExecutor
            processed_images = []
            valid_paths = []  # Track which paths successfully loaded
            actual_workers = 4

            for batch_start in range(0, len(chunk_paths), imagenet_batch_size):
                batch_end = min(batch_start + imagenet_batch_size, len(chunk_paths))
                batch_paths = chunk_paths[batch_start:batch_end]

                with ThreadPoolExecutor(max_workers=actual_workers) as executor:
                    results = list(executor.map(
                        _load_and_resize_image,
                        [(str(p), IMAGE_SIZE) for p in batch_paths]
                    ))

                # Filter successful loads and track paths
                for path, arr in zip(batch_paths, results):
                    if arr is not None:
                        valid_paths.append(path)
                        processed_images.append(arr)

            if len(processed_images) == 0:
                print(f"      No images loaded in this chunk")
                chunk_idx += 1
                continue

            # Convert to tensor and normalize
            try:
                batch_tensor = torch.from_numpy(np.stack(processed_images, axis=0)).to(device)
                del processed_images
                normalized_batch = normalize_for_model(batch_tensor)
                del batch_tensor
            except Exception as e:
                print(f"      Warning: Batch processing failed: {e}")
                chunk_idx += 1
                continue

            # Query model in sub-batches
            print(f"      Querying {len(valid_paths)} images...")
            all_preds = []
            for i in range(0, normalized_batch.shape[0], max_batch_size):
                batch = normalized_batch[i:i + max_batch_size]
                if torch.cuda.is_available():
                    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        pred = self.model(batch)
                else:
                    with torch.inference_mode():
                        pred = self.model(batch)
                all_preds.append(pred.cpu())  # Move to CPU immediately
                del batch, pred

            predictions = torch.cat(all_preds, dim=0)
            del all_preds, normalized_batch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self.query_counter += predictions.shape[0]

            # Infer num_classes on first chunk
            if num_classes is None:
                num_classes = predictions.shape[1]
                self.num_of_classes = num_classes
                self.num_classes_inferred = True
                target_per_class = target_size // num_classes
                print(f"      Inferred {num_classes} classes, target per class: {target_per_class}")
                if self.enable_multipath and self.generation_memory.num_classes == 0:
                    self.generation_memory.num_classes = num_classes

            # Store lightweight references: (file_path, prediction_cpu, confidence)
            for path, pred in zip(valid_paths, predictions):
                pred_class = torch.argmax(pred).item()
                confidence = torch.max(pred).item()
                samples_by_class[pred_class].append((str(path), pred, confidence))

            total_processed += len(valid_paths)

            # Print progress
            class_counts = {c: len(samples_by_class[c]) for c in range(num_classes)}
            min_count = min(class_counts.values()) if class_counts else 0
            max_count = max(class_counts.values()) if class_counts else 0
            deficient = sum(1 for c in range(num_classes) if class_counts.get(c, 0) < target_per_class)
            print(f"      Distribution: min={min_count}, max={max_count}, total={total_processed}")
            print(f"      Classes below target ({target_per_class}): {deficient}")

            if deficient == 0:
                print(f"\n    SUCCESS: All classes have at least {target_per_class} samples!")
                break

            chunk_idx += 1

        # ============================================================
        # PHASE 2: Select balanced samples (no duplicates)
        # ============================================================

        # Sort each class by confidence (descending)
        for class_id in samples_by_class:
            samples_by_class[class_id] = sorted(samples_by_class[class_id], key=lambda x: x[2], reverse=True)

        # First pass: select target_per_class from each class (or all if less)
        # selected_samples: list of (file_path, prediction, class_id)
        selected_samples = []
        extra_samples = []  # Extras from overrepresented classes
        final_distribution = {}

        for class_id in range(num_classes):
            class_samples = samples_by_class.get(class_id, [])

            if len(class_samples) >= target_per_class:
                selected = class_samples[:target_per_class]
                extras = class_samples[target_per_class:]
                for path, pred, conf in extras:
                    extra_samples.append((path, pred, conf, class_id))
            else:
                selected = class_samples

            final_distribution[class_id] = len(selected)
            for path, pred, conf in selected:
                selected_samples.append((path, pred, class_id))

        initial_selected = len(selected_samples)
        print(f"    Initial selection: {initial_selected} samples")
        print(f"    Extra samples available: {len(extra_samples)}")

        # Second pass: BOTTOM-UP FILL approach for distributing extras evenly
        # Find class with fewest extras, give ALL classes that many, exhaust smallest, repeat
        if initial_selected < target_size and len(extra_samples) > 0:
            deficit = target_size - initial_selected
            print(f"    Need {deficit} more samples, using bottom-up fill approach...")

            # Group extras by class
            extras_by_class = defaultdict(list)
            for path, pred, conf, class_id in extra_samples:
                extras_by_class[class_id].append((path, pred, conf, class_id))

            # Track how many extras each class has available
            extras_available = {c: len(extras_by_class.get(c, [])) for c in range(num_classes)}
            classes_with_extras = set(c for c in range(num_classes) if extras_available[c] > 0)

            print(f"    Classes with extras: {len(classes_with_extras)}")
            print(f"    Extras per class: {[extras_available[c] for c in range(num_classes)]}")

            # Track how many we're taking from each class
            extras_to_add_per_class = {c: 0 for c in range(num_classes)}
            remaining_deficit = deficit

            # Bottom-up fill: find class with fewest extras, give all classes that many
            while remaining_deficit > 0 and len(classes_with_extras) > 0:
                # Find the class with the fewest remaining extras
                min_extras_class = min(classes_with_extras, key=lambda c: extras_available[c] - extras_to_add_per_class[c])
                min_extras_remaining = extras_available[min_extras_class] - extras_to_add_per_class[min_extras_class]

                if min_extras_remaining <= 0:
                    # This class is exhausted, remove it
                    classes_with_extras.discard(min_extras_class)
                    continue

                # How many can we give to each class? Limited by:
                # 1. The min_extras_remaining (to exhaust the smallest class)
                # 2. remaining_deficit / number of classes (to not overshoot)
                num_active_classes = len(classes_with_extras)
                max_per_class = (remaining_deficit + num_active_classes - 1) // num_active_classes  # ceiling division
                give_each = min(min_extras_remaining, max_per_class)

                # Give each active class this many (if they have enough)
                for class_id in list(classes_with_extras):
                    if remaining_deficit <= 0:
                        break
                    available = extras_available[class_id] - extras_to_add_per_class[class_id]
                    to_add = min(give_each, available, remaining_deficit)
                    if to_add > 0:
                        extras_to_add_per_class[class_id] += to_add
                        remaining_deficit -= to_add
                        # Check if this class is now exhausted
                        if extras_to_add_per_class[class_id] >= extras_available[class_id]:
                            classes_with_extras.discard(class_id)

            # Add the calculated extras from each class
            added = 0
            for class_id in range(num_classes):
                num_to_add = extras_to_add_per_class[class_id]
                if num_to_add > 0:
                    for path, pred, conf, cid in extras_by_class[class_id][:num_to_add]:
                        selected_samples.append((path, pred, class_id))
                    final_distribution[class_id] += num_to_add
                    added += num_to_add

            print(f"    Added {added} extra samples distributed across {len([c for c in extras_to_add_per_class if extras_to_add_per_class[c] > 0])} classes")

        print(f"    Final selection: {len(selected_samples)} unique samples")

        # Print distribution
        dist_str = ", ".join([f"{c}:{final_distribution[c]}" for c in range(num_classes)])
        print(f"    Distribution: [{dist_str}]")
        min_final = min(final_distribution.values())
        max_final = max(final_distribution.values())
        print(f"    Min: {min_final}, Max: {max_final}, Ratio: {max_final/max(min_final,1):.2f}x")

        # Shuffle selected samples
        random.shuffle(selected_samples)

        # ============================================================
        # PHASE 3: Load selected images in chunks and save as generation 0
        # ============================================================
        print(f"\n  PHASE 3: Loading selected images and saving generation 0...")

        # Prepare save path
        population_size_cfg = Config.instance["population_size"]
        k = Config.instance["k"]
        search_spread = Config.instance["search_spread"]
        diversity_weight = Config.instance.get("diversity_weight", 0.0)
        novelty_weight = Config.instance.get("novelty_weight", 0.0)
        class_balance_weight = Config.instance.get("class_balance_weight", 0.0)
        save_mode = Config.instance.get("save_mode", "full")
        save_chunk_size = Config.instance.get('save_chunk_size', 200)

        bandit_suffix = "_psychedelic_bandit" if self.use_bandit else ""
        directory = f"{data_directory}/{self.model_name}_{population_size_cfg}_k{k}_spread{search_spread}_div{diversity_weight}_nov{novelty_weight}_bal{class_balance_weight}{bandit_suffix}/{generations}_generations"
        os.makedirs(directory, exist_ok=True)
        file_path = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_0"

        # Process and save in chunks (like other generations do)
        from concurrent.futures import ThreadPoolExecutor
        total_to_save = len(selected_samples)
        load_chunk_size = 200  # Load 200 images at a time to avoid OOM
        saved_count = 0
        chunk_num = 0

        for chunk_start in range(0, total_to_save, load_chunk_size):
            chunk_end = min(chunk_start + load_chunk_size, total_to_save)
            chunk_samples = selected_samples[chunk_start:chunk_end]

            print(f"    Processing chunk {chunk_num}: samples {chunk_start}-{chunk_end}")

            # Extract paths and predictions for this chunk
            paths = [s[0] for s in chunk_samples]
            predictions = [s[1] for s in chunk_samples]

            # Load images
            with ThreadPoolExecutor(max_workers=4) as executor:
                image_arrays = list(executor.map(
                    _load_and_resize_image,
                    [(p, IMAGE_SIZE) for p in paths]
                ))

            # Build samples for this chunk
            chunk_data = []
            for i, (arr, pred) in enumerate(zip(image_arrays, predictions)):
                if arr is not None:
                    img_tensor = torch.from_numpy(arr)
                    img_tensor = normalize_for_model(img_tensor.unsqueeze(0))
                    # Keep on CPU for saving
                    chunk_data.append((img_tensor, pred.unsqueeze(0) if pred.dim() == 1 else pred))

            # Save this chunk
            if len(chunk_data) > 0:
                chunk_file_path = f"{file_path}_chunk{chunk_num}"
                inputs = np.array([sample[0].squeeze(0).cpu().float().numpy() for sample in chunk_data])
                labels = np.array([sample[1].squeeze(0).cpu().float().numpy() for sample in chunk_data])
                np.save(chunk_file_path + "_input.npy", inputs)
                np.save(chunk_file_path + "_labels.npy", labels)
                saved_count += len(chunk_data)
                print(f"      Saved chunk {chunk_num}: {len(chunk_data)} samples")

            del chunk_data, image_arrays
            gc.collect()
            chunk_num += 1

        print(f"    Saved {saved_count} samples across {chunk_num} chunks")

        # Clean up
        del samples_by_class, selected_samples
        gc.collect()

        print("="*70 + "\n")

        # Return empty list - main loop will load from disk
        return []

    def predict_and_create_proxy_dataset(self, population, cur_generation, generations):
        """Query the victim in small batches with memory-efficient inference."""
        data_directory = Config.instance["data_directory"]
        population_size = Config.instance["population_size"]
        k = Config.instance["k"]
        search_spread = Config.instance["search_spread"]
        diversity_weight = Config.instance.get("diversity_weight", 0.0)
        novelty_weight = Config.instance.get("novelty_weight", 0.0)
        class_balance_weight = Config.instance.get("class_balance_weight", 0.0)

        # Use stored filename target if available (for resume consistency), otherwise use generations
        filename_gen_target = getattr(self, '_filename_gen_target', generations)

        # Include diversity/novelty/class_balance weights in path
        # Add _psychedelic_bandit suffix if using bandit
        bandit_suffix = "_psychedelic_bandit" if self.use_bandit else ""
        directory = f"{data_directory}/{self.model_name}_{population_size}_k{k}_spread{search_spread}_div{diversity_weight}_nov{novelty_weight}_bal{class_balance_weight}{bandit_suffix}/{generations}_generations"
        os.makedirs(directory, exist_ok=True)

        file_path = f"{directory}/Toward_proxy_dataset_confidence_{filename_gen_target}_batch_{cur_generation}"
        save_mode = Config.instance.get("save_mode", "full")

        # Check if files already exist (check both chunk format and legacy single file format)
        import glob as glob_module
        if save_mode in ['minimal', 'compressed']:
            # Check for chunked files first
            chunk_files = glob_module.glob(file_path + "_chunk*_input.npy.gz")
            # Check for legacy single file
            legacy_files_exist = (os.path.exists(file_path + "_input.npy.gz") and
                                os.path.exists(file_path + "_labels.npy.gz"))
            files_exist = len(chunk_files) > 0 or legacy_files_exist
        else:
            # Check for chunked files first
            chunk_files = glob_module.glob(file_path + "_chunk*_input.npy")
            # Check for legacy single file
            legacy_files_exist = (os.path.exists(file_path + "_input.npy") and
                                os.path.exists(file_path + "_labels.npy"))
            files_exist = len(chunk_files) > 0 or legacy_files_exist

        # If files exist, load and return
        if files_exist:
            print(f"Generation {cur_generation}: Found existing files, loading instead of regenerating...")

            try:
                use_gpu = Config.instance.get('use_gpu_storage', True)
                cur_dataset = load_population_from_disk(file_path, save_mode=save_mode, use_gpu=use_gpu)

                if cur_dataset is not None:
                    self.query_counter += len(cur_dataset)
                    storage_type = "GPU VRAM" if use_gpu and torch.cuda.is_available() else "CPU RAM"
                    print(f"Successfully loaded {len(cur_dataset)} samples from existing generation {cur_generation} to {storage_type}")

                    # Infer number of classes from prediction tensor if not yet inferred
                    if not self.num_classes_inferred:
                        self.num_of_classes = cur_dataset[0][1].shape[1]
                        self.num_classes_inferred = True
                        print(f"Inferred number of classes from loaded data: {self.num_of_classes}")
                        # Sync the inferred num_classes to GenerationMemory
                        if self.enable_multipath and self.generation_memory.num_classes == 0:
                            self.generation_memory.num_classes = self.num_of_classes
                            print(f"Synced num_classes={self.num_of_classes} to GenerationMemory")

                    # Cleanup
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

        # Generate new data - process in smaller chunks to avoid memory spikes
        max_batch_size = Config.instance["genetic_alg_prediction_max_batch_size"]
        batch_size = min(max_batch_size, len(population))
        model_prediction_list = []

        # Handle empty population case
        if len(population) == 0 or batch_size == 0:
            print("  Warning: Empty population, returning empty results")
            return []

        print(f"  Querying model with {len(population)} images in batches of {batch_size}...")

        for i in range(0, len(population), batch_size):
            batch = torch.cat(population[i:i + batch_size], dim=0).to(self.device)

            if torch.cuda.is_available():
                with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    batch_prediction = self.model(batch)
            else:
                with torch.inference_mode():
                    batch_prediction = self.model(batch)

            # Keep predictions on same device as images (GPU) to avoid memory transfer
            # Only detach, don't move to CPU
            model_prediction_list.append(batch_prediction.detach())
            del batch, batch_prediction

            # Periodic cleanup
            if (i // batch_size) % 10 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        model_prediction = torch.cat(model_prediction_list, dim=0)
        del model_prediction_list
        gc.collect()

        self.query_counter += model_prediction.shape[0]

        # Infer number of classes from prediction tensor if not yet inferred
        if not self.num_classes_inferred:
            self.num_of_classes = model_prediction.shape[1]
            self.num_classes_inferred = True
            print(f"Inferred number of classes: {self.num_of_classes}")
            # Sync the inferred num_classes to GenerationMemory
            if self.enable_multipath and self.generation_memory.num_classes == 0:
                self.generation_memory.num_classes = self.num_of_classes
                print(f"Synced num_classes={self.num_of_classes} to GenerationMemory")

        list_of_confidence = list(torch.split(model_prediction, split_size_or_sections=1, dim=0))
        cur_dataset = [(population[i], list_of_confidence[i]) for i in range(len(list_of_confidence))]

        # Clear intermediate data
        del list_of_confidence, model_prediction
        gc.collect()

        # POST-MUTATION BALANCING: Aggressively downsample dominant classes in full population
        # This is critical because mutations preserve class predictions - balancing top-k isn't enough
        if self.enable_multipath and self.num_of_classes > 0 and cur_generation >= 2:
            # Count classes in the full population
            full_pop_classes = []
            for img, pred in cur_dataset:
                pred_class = torch.argmax(pred).item()
                full_pop_classes.append(pred_class)

            from collections import Counter
            class_counts_full = Counter(full_pop_classes)
            total_samples = len(cur_dataset)
            expected_per_class = total_samples / self.num_of_classes

            # Find dominant classes (more than 2x expected)
            dominant_in_full = {c: cnt for c, cnt in class_counts_full.items()
                               if cnt > expected_per_class * 2.0}

            if dominant_in_full:
                # Calculate target: cap dominant classes at 1.5x expected (more aggressive than 2x)
                target_max = int(expected_per_class * 1.5)

                # Group samples by class
                samples_by_class = defaultdict(list)
                for idx, (img, pred) in enumerate(cur_dataset):
                    pred_class = full_pop_classes[idx]
                    samples_by_class[pred_class].append((img, pred, idx))

                # Build balanced dataset: keep all from non-dominant, subsample dominant
                balanced_dataset = []
                total_removed = 0
                removal_details = {}

                for class_id in range(self.num_of_classes):
                    class_samples = samples_by_class.get(class_id, [])
                    if class_id in dominant_in_full and len(class_samples) > target_max:
                        # Sort by confidence (keep highest confidence samples)
                        class_samples_sorted = sorted(class_samples,
                                                     key=lambda x: torch.max(x[1]).item(),
                                                     reverse=True)
                        kept = class_samples_sorted[:target_max]
                        removed = len(class_samples) - target_max
                        total_removed += removed
                        removal_details[class_id] = {'original': len(class_samples), 'kept': target_max, 'removed': removed}
                        balanced_dataset.extend([(img, pred) for img, pred, idx in kept])
                    else:
                        balanced_dataset.extend([(img, pred) for img, pred, idx in class_samples])

                if total_removed > 0:
                    print(f"\n   🎯 POST-MUTATION BALANCING (full population):")
                    print(f"      Target max per class: {target_max} (1.5x expected: {expected_per_class:.0f})")
                    for class_id, details in sorted(removal_details.items(), key=lambda x: x[1]['removed'], reverse=True)[:5]:
                        print(f"      Class {class_id}: {details['original']} → {details['kept']} (removed {details['removed']})")
                    print(f"      Total: {len(cur_dataset)} → {len(balanced_dataset)} samples (removed {total_removed})")

                    cur_dataset = balanced_dataset
                    del balanced_dataset, samples_by_class
                    gc.collect()

        chunk_size = Config.instance.get('save_chunk_size', 4000)
        save_tensor_list_to_file(cur_dataset, file_path, save_mode=save_mode, chunk_size=chunk_size)

        keep_last_n = Config.instance.get("keep_last_n_generations", None)
        if keep_last_n is not None and cur_generation >= keep_last_n:
            gen_to_delete = cur_generation - keep_last_n
            old_file_pattern = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{gen_to_delete}"

            # Delete old single files (legacy format)
            for ext in ["_input.npy", "_labels.npy", "_input.npy.gz", "_labels.npy.gz"]:
                old_file = old_file_pattern + ext
                if os.path.exists(old_file):
                    os.remove(old_file)

            # Delete old chunk files (new format)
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

    def _apply_random_mutation(self, input_tensor, mutation_strategies):
        """
        Apply a random mutation to an input tensor.
        This allows injected historical samples to continue evolving instead of being static copies.
        """
        strategy = random.choice(mutation_strategies)

        # Denormalize for mutation
        input_denorm = denormalize_from_model(input_tensor)

        try:
            if strategy == 'perlin_warp':
                mutated = perlin_warp(input_denorm,
                                     scale=random.uniform(20, 50),
                                     strength=random.uniform(10, 40))
            elif strategy == 'color_shift':
                mutated = psychedelic_color_shift(input_denorm)
            elif strategy == 'swirl':
                mutated = swirl_transform(input_denorm,
                                         strength=random.uniform(0.5, 3.0))
            elif strategy == 'organic_mix':
                # For organic_mix, use the same image twice (self-blend)
                mutated = organic_region_mix(input_denorm, input_denorm,
                                            num_blobs=random.randint(3, 8))
            elif strategy == 'kaleidoscope':
                mutated = kaleidoscope_mutation(input_denorm,
                                               num_sectors=random.choice([3, 4, 6, 8]))
            elif strategy == 'spectral_shift':
                mutated = spectral_color_shift(input_denorm)
            elif strategy == 'smooth_noise':
                mutated = smooth_noise_mutation(input_denorm,
                                               strength=random.uniform(0.03, 0.08))
            elif strategy == 'geometric':
                mutated = geometric_mutation(input_denorm,
                                            max_rotation=random.randint(10, 20))
            elif strategy == 'photometric':
                mutated = photometric_mutation(input_denorm)
            elif strategy == 'gradient_blend':
                mutated = gradient_blend_mutation(input_denorm,
                                                 angle=random.uniform(0, 360))
            else:
                # Fallback: return unchanged
                mutated = input_denorm

            # Renormalize for model
            mutated_norm = normalize_for_model(mutated)
            return mutated_norm

        except Exception as e:
            # If mutation fails, return original (normalized)
            return input_tensor

    def _find_last_completed_generation(self, directory, generations, save_mode):
        """Find the last generation that was fully saved to disk.

        Returns a tuple: (last_complete_gen, original_gen_target) where:
        - last_complete_gen: generation number of the last complete generation, or -1 if none found
        - original_gen_target: the original generations target used when files were saved (for filename pattern)

        This method searches for files with ANY generation target in the filename, allowing
        resumption even when the target number of generations has changed.
        """
        import glob as glob_module
        import re

        # First, discover what generation targets exist in the directory
        # Look for files matching pattern: Toward_proxy_dataset_confidence_N_batch_M
        if save_mode in ['minimal', 'compressed']:
            all_files = glob_module.glob(f"{directory}/Toward_proxy_dataset_confidence_*_batch_*_chunk*_input.npy.gz")
            if not all_files:
                all_files = glob_module.glob(f"{directory}/Toward_proxy_dataset_confidence_*_batch_*_input.npy.gz")
        else:
            all_files = glob_module.glob(f"{directory}/Toward_proxy_dataset_confidence_*_batch_*_chunk*_input.npy")
            if not all_files:
                all_files = glob_module.glob(f"{directory}/Toward_proxy_dataset_confidence_*_batch_*_input.npy")

        if not all_files:
            return -1, generations  # No files found, use current target

        # Extract generation targets and batch numbers from filenames
        # Pattern: Toward_proxy_dataset_confidence_<gen_target>_batch_<batch_num>
        pattern = re.compile(r'Toward_proxy_dataset_confidence_(\d+)_batch_(\d+)')

        gen_targets = set()
        batches_by_target = {}

        for f in all_files:
            match = pattern.search(f)
            if match:
                gen_target = int(match.group(1))
                batch_num = int(match.group(2))
                gen_targets.add(gen_target)
                if gen_target not in batches_by_target:
                    batches_by_target[gen_target] = set()
                batches_by_target[gen_target].add(batch_num)

        if not gen_targets:
            return -1, generations

        # Find the generation target with the most batches (most complete run)
        # Prefer targets that match our current target if they have data
        best_target = None
        best_max_batch = -1

        for target in sorted(gen_targets, reverse=True):  # Check larger targets first
            batches = batches_by_target.get(target, set())
            if batches:
                max_batch = max(batches)
                # Check for contiguous batches from 0
                contiguous_max = -1
                for b in range(max_batch + 1):
                    if b in batches:
                        contiguous_max = b
                    else:
                        break

                if contiguous_max > best_max_batch:
                    best_max_batch = contiguous_max
                    best_target = target

        if best_target is None or best_max_batch < 0:
            return -1, generations

        print(f"📁 Found existing files with generation target {best_target}, batches 0-{best_max_batch}")
        return best_max_batch, best_target

    def run_genetic_algorithm(self, generations, k, epsilon, population_size, search_spread,
                              diversity_weight=0.3, novelty_weight=0.2):
        # Initialize generation memory with k now that we have it
        if self.enable_multipath and not hasattr(self.generation_memory, 'k'):
            self.generation_memory.k = k
            self.generation_memory.cache_ratio = Config.instance.get('multipath_cache_ratio', 0.05)
            self.generation_memory.samples_per_class_cache = int(k * self.generation_memory.cache_ratio)
            print(f"🗄️  Cache size: {self.generation_memory.samples_per_class_cache} samples per class (based on k={k})")

        # Check if using disk-backed population
        use_disk_population = Config.instance.get('use_disk_population', True)
        keep_population_in_ram = Config.instance.get('keep_population_in_ram', False)
        use_gpu = Config.instance.get('use_gpu_storage', True)
        save_mode = Config.instance.get('save_mode', 'full')
        data_directory = Config.instance["data_directory"]
        class_balance_weight = Config.instance.get('class_balance_weight', 0.0)

        # Include diversity/novelty/class_balance weights in path
        # Add _psychedelic_bandit suffix if using bandit
        bandit_suffix = "_psychedelic_bandit" if self.use_bandit else ""
        directory = f"{data_directory}/{self.model_name}_{population_size}_k{k}_spread{search_spread}_div{diversity_weight}_nov{novelty_weight}_bal{class_balance_weight}{bandit_suffix}/{generations}_generations"

        storage_strategy = "GPU VRAM" if use_gpu and torch.cuda.is_available() else "CPU RAM"
        if use_disk_population and not keep_population_in_ram:
            storage_strategy = f"Disk-backed (loaded to {storage_strategy} on-demand)"

        print(f"Population storage strategy: {storage_strategy}")
        print(f"Population will be {'kept in memory' if keep_population_in_ram else 'cleared after each generation'}")
        print()

        # Initialize Multi-Armed Bandit if enabled
        if self.use_bandit:
            strategy_names = ['perlin_warp', 'color_shift', 'swirl', 'organic_mix',
                             'kaleidoscope', 'spectral_shift', 'smooth_noise',
                             'geometric', 'photometric', 'gradient_blend']
            bandit_algorithm = Config.instance.get('bandit_algorithm', 'ucb')
            bandit_window_size = Config.instance.get('bandit_window_size', 5)

            self.bandit = MutationStrategyBandit(strategy_names,
                                                 algorithm=bandit_algorithm,
                                                 window_size=bandit_window_size)
            print(f"🎰 Multi-Armed Bandit ENABLED")
            print(f"  Algorithm: {bandit_algorithm.upper()}")
            print(f"  Strategies: {len(strategy_names)}")
            print(f"  Window size: {bandit_window_size}")
            print()

        # Check for existing generations to resume from
        last_complete_gen, original_gen_target = self._find_last_completed_generation(directory, generations, save_mode)
        start_generation = 0
        population = None

        # Store original_gen_target for use in predict_and_create_proxy_dataset
        self._filename_gen_target = original_gen_target

        if last_complete_gen >= 0:
            print(f"📂 Found existing generations on disk (0 to {last_complete_gen})")
            if original_gen_target != generations:
                print(f"   (Files were saved with target={original_gen_target}, current target={generations})")

            if last_complete_gen >= generations - 1:
                # All generations already complete
                print(f"✅ All {generations} generations already complete!")
                file_path = f"{directory}/Toward_proxy_dataset_confidence_{original_gen_target}_batch_{generations - 1}"
                population = load_population_from_disk(file_path, save_mode=save_mode, use_gpu=use_gpu)
                return population

            # Resume from the last complete generation (processing it will create the next one)
            start_generation = last_complete_gen
            print(f"🔄 Resuming from generation {start_generation} (will create generation {start_generation + 1} and beyond)")

            # Load the last complete generation to continue from (use original filename pattern)
            file_path = f"{directory}/Toward_proxy_dataset_confidence_{original_gen_target}_batch_{last_complete_gen}"
            population = load_population_from_disk(file_path, save_mode=save_mode, use_gpu=use_gpu)

            if population is not None:
                print(f"  Loaded generation {last_complete_gen}: {len(population)} samples")

                # Infer number of classes
                if not self.num_classes_inferred:
                    self.num_of_classes = population[0][1].shape[1]
                    self.num_classes_inferred = True
                    print(f"  Inferred number of classes: {self.num_of_classes}")
                    if self.enable_multipath and self.generation_memory.num_classes == 0:
                        self.generation_memory.num_classes = self.num_of_classes
            else:
                print(f"  ⚠️ Failed to load generation {last_complete_gen}, starting from scratch")
                start_generation = 0
                last_complete_gen = -1
                original_gen_target = generations

        # Generate initial population only if we don't have one
        if population is None:
            population = self.generate_population(population_size, generations)

        # CRITICAL: If using disk-backed mode, clear the population from memory
        if use_disk_population and not keep_population_in_ram:
            print("🗑️  Disk-backed mode: Clearing population from memory (saved on disk)")
            del population
            population = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("  Memory cleared. Will reload from disk when needed.\n")

        for generation in range(start_generation, generations):
            # Aggressive memory cleanup before each generation
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            start_time = time.time()

            # CRITICAL: Load population from disk if using disk-backed mode
            # Skip loading if we already have population in memory (first iteration after fresh generation)
            if use_disk_population and not keep_population_in_ram and population is None:
                # Use original_gen_target for consistent filenames (continues from previous run)
                file_path = f"{directory}/Toward_proxy_dataset_confidence_{original_gen_target}_batch_{generation}"
                print(f"📂 Loading generation {generation} from disk...")
                population = load_population_from_disk(file_path, save_mode=save_mode, use_gpu=use_gpu)

                if population is None:
                    print(f"ERROR: Could not load generation {generation} from disk!")
                    break
                print(f"  Loaded {len(population)} samples to {storage_strategy.split('(')[0].strip()}")

                # Infer number of classes from prediction tensor if not yet inferred
                if not self.num_classes_inferred:
                    self.num_of_classes = population[0][1].shape[1]
                    self.num_classes_inferred = True
                    print(f"Inferred number of classes from loaded population: {self.num_of_classes}")
                    # Sync the inferred num_classes to GenerationMemory
                    if self.enable_multipath and self.generation_memory.num_classes == 0:
                        self.generation_memory.num_classes = self.num_of_classes
                        print(f"Synced num_classes={self.num_of_classes} to GenerationMemory")

            # Calculate fitness using diversity-based approach (always uses probabilistic vectors)
            class_balance_weight = Config.instance.get('class_balance_weight', 0.5)
            fitnesses, predicted_classes = diversity_fitness(
                population, epsilon, archive=self.archive if len(self.archive) > 0 else None,
                diversity_weight=diversity_weight, novelty_weight=novelty_weight,
                class_balance_weight=class_balance_weight
            )

            fitness_avg = np.mean(fitnesses)
            self.avg_fitness.append(fitness_avg)

            class_counts = defaultdict(int)
            for pred_class in predicted_classes:
                class_counts[pred_class] += 1
            self.class_coverage_history.append(dict(class_counts))

            # CRITICAL: Detect class dominance BEFORE recording generation
            # This ensures we use historical data to detect underrepresented classes
            dominance_info = self.generation_memory.detect_class_dominance(generation, population)

            # Record generation in memory brain for multi-path exploration
            # This updates class_last_seen with current generation data
            file_path = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{generation}"
            self.generation_memory.record_generation(generation, population, fitnesses, file_path)

            # Update bandit rewards based on previous generation's strategy performance
            if self.use_bandit and generation > 0 and len(self.strategy_sample_map_history) > 0:
                prev_strategy_map = self.strategy_sample_map_history[-1]
                predictions_tensor = torch.cat([ind[1] for ind in population])
                current_pop_size = len(population)

                for strategy_name, sample_indices in prev_strategy_map.items():
                    if len(sample_indices) == 0:
                        continue

                    # Filter out indices that are out of bounds (population may have shrunk due to balancing)
                    valid_indices = [idx for idx in sample_indices if idx < current_pop_size]
                    if len(valid_indices) == 0:
                        continue
                    valid_indices = np.array(valid_indices)

                    # Get predictions and classes for samples from this strategy
                    strategy_predictions = predictions_tensor[valid_indices]
                    strategy_pred_classes = predicted_classes[valid_indices]

                    # Update bandit rewards
                    self.bandit.update_rewards(
                        strategy_name=strategy_name,
                        samples_generated=len(valid_indices),
                        victim_predictions=strategy_predictions,
                        predicted_classes=strategy_pred_classes,
                        generation=generation,
                        class_distribution=class_counts
                    )

            # Debug: Always print dominance info for Gen 3+
            if generation >= 3:
                print(f"\n📊 Gen {generation} Dominance Check: {dominance_info['reason']}")
                print(f"   Should inject: {dominance_info['should_inject']}")

            # Use multi-stage selection for both modes to ensure class diversity
            top_k_population, top_k_fitnesses = multi_stage_selection(population, fitnesses, predicted_classes, k, self.num_of_classes)

            # Multi-path exploration: Inject historical samples if needed
            if dominance_info['should_inject']:
                print(f"\n🔄 Multi-path injection triggered at generation {generation}")
                print(f"   Reason: {dominance_info['reason']}")
                print(f"   Underrepresented classes: {dominance_info['missing_classes'][:10]}...")  # Show first 10

                # DYNAMIC INJECTION RATIO: Scale based on how dominant the top class is
                # More dominance = more aggressive replacement
                base_ratio = self.generation_memory.injection_ratio  # e.g., 0.40
                over_representation = dominance_info['over_representation']  # e.g., 7.1x

                # Scale injection ratio:
                # - At 3x dominance (threshold): use base_ratio (40%)
                # - At 6x dominance: use 60%
                # - At 10x+ dominance: use 80% (cap)
                dominance_scale = min(2.0, (over_representation - 3.0) / 3.0)  # 0.0 to 2.0
                dynamic_ratio = min(0.80, base_ratio * (1.0 + dominance_scale))

                num_to_inject = int(k * dynamic_ratio)
                print(f"   Base injection ratio: {base_ratio:.0%}, Dynamic ratio: {dynamic_ratio:.0%} (dominance: {over_representation:.1f}x)")
                print(f"   Attempting to inject {num_to_inject} samples from {len(dominance_info['missing_classes'])} underrepresented classes")
                historical_samples = self.generation_memory.get_historical_samples_for_injection(
                    target_classes=dominance_info['missing_classes'],
                    num_samples=num_to_inject
                )

                if historical_samples is not None and len(historical_samples) > 0:
                    print(f"   ✅ Successfully loaded {len(historical_samples)} historical samples")

                    # Get predictions for top_k to identify which class each sample belongs to
                    top_k_predictions = torch.cat([item[1] for item in top_k_population], dim=0)
                    top_k_classes = torch.argmax(top_k_predictions, dim=1).cpu().numpy()
                    dominant_class_ids = set(dominance_info['dominant_classes'])

                    # Create list of (sample, fitness, class) tuples
                    top_k_with_info = [(top_k_population[i], top_k_fitnesses[i], top_k_classes[i]) for i in range(len(top_k_population))]

                    # AGGRESSIVE BALANCING: Cut dominant classes down to match other classes
                    # Separate dominant class samples from others
                    dominant_samples = [(s, f, c) for s, f, c in top_k_with_info if c in dominant_class_ids]
                    other_samples = [(s, f, c) for s, f, c in top_k_with_info if c not in dominant_class_ids]

                    # Sort dominant samples by fitness (worst first to remove worst performers)
                    dominant_samples.sort(key=lambda x: x[1], reverse=True)  # Worst fitness first
                    other_samples.sort(key=lambda x: x[1])  # Best fitness first (keep best)

                    # Calculate target count for dominant classes based on OTHER classes' median
                    # This ensures dominant classes are cut down to match the rest
                    other_class_counts = defaultdict(int)
                    for _, _, c in other_samples:
                        other_class_counts[c] += 1

                    if len(other_class_counts) > 0:
                        other_counts_list = sorted(other_class_counts.values())
                        median_other_count = other_counts_list[len(other_counts_list) // 2]
                        # Target: dominant classes should have at most median of others (or slightly above)
                        target_per_dominant_class = int(median_other_count * 1.2)  # Allow 20% buffer
                    else:
                        # Fallback: use expected count per class
                        target_per_dominant_class = max(1, len(top_k_with_info) // self.num_classes)

                    # Calculate how many to remove from EACH dominant class to reach target
                    dominant_class_counts = defaultdict(int)
                    for _, _, c in dominant_samples:
                        dominant_class_counts[c] += 1

                    # Calculate total excess across all dominant classes
                    total_excess = 0
                    excess_per_class = {}
                    for class_id, count in dominant_class_counts.items():
                        excess = max(0, count - target_per_dominant_class)
                        excess_per_class[class_id] = excess
                        total_excess += excess

                    print(f"   📊 Dominant class rebalancing:")
                    print(f"      Target per dominant class: {target_per_dominant_class} (median of others: {median_other_count if len(other_class_counts) > 0 else 'N/A'})")
                    for class_id, count in sorted(dominant_class_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                        excess = excess_per_class[class_id]
                        print(f"      Class {class_id}: {count} samples → remove {excess} (keep {count - excess})")

                    # Remove ALL excess from dominant classes (not just what we can inject)
                    dominant_to_remove = total_excess

                    # How many we can actually inject to replace
                    num_actual_inject = min(len(historical_samples), num_to_inject, dominant_to_remove)

                    # If we can't inject enough, we still remove the excess but final pop will be smaller
                    # This is intentional - better to have smaller balanced pop than large imbalanced one
                    other_to_remove = 0  # Don't remove from other classes anymore

                    # Track per-class removal counts for reporting
                    removal_per_class = defaultdict(int)

                    # Group dominant samples by class, keeping best fitness per class
                    dominant_by_class = defaultdict(list)
                    for s, f, c in dominant_samples:
                        dominant_by_class[c].append((s, f, c))

                    # Sort each class's samples by fitness (best first = lowest fitness value)
                    for class_id in dominant_by_class:
                        dominant_by_class[class_id].sort(key=lambda x: x[1])  # Best fitness first

                    # Keep only target_per_dominant_class from each dominant class
                    kept_dominant_samples = []
                    for class_id, samples in dominant_by_class.items():
                        kept = samples[:target_per_dominant_class]  # Keep best N
                        removed = len(samples) - len(kept)
                        removal_per_class[class_id] = removed
                        kept_dominant_samples.extend([s for s, f, c in kept])

                    # Keep all samples from non-dominant classes
                    kept_samples = kept_dominant_samples + [s for s, f, c in other_samples]

                    # MUTATE INJECTED SAMPLES: Apply random mutations for continued evolution
                    # If we have fewer historical samples than needed, cycle through them multiple times
                    # with different mutations to create diverse variations
                    num_available = len(historical_samples)

                    if num_available < num_actual_inject:
                        num_cycles = (num_actual_inject + num_available - 1) // num_available  # Ceiling division
                        print(f"   🔄 Augmenting {num_available} historical samples into {num_actual_inject} variations ({num_cycles} cycles with different mutations)...")
                    else:
                        num_cycles = 1
                        print(f"   🔄 Applying random mutations to {num_actual_inject} injected samples...")

                    injected_samples = []
                    mutation_strategies = ['perlin_warp', 'color_shift', 'swirl', 'organic_mix',
                                          'kaleidoscope', 'spectral_shift', 'smooth_noise',
                                          'geometric', 'photometric', 'gradient_blend']

                    # Cycle through available samples, applying different mutations each pass
                    samples_created = 0
                    cycle_num = 0
                    while samples_created < num_actual_inject:
                        cycle_num += 1
                        # Shuffle mutation strategies each cycle to ensure different transformations
                        random.shuffle(mutation_strategies)

                        for input_tensor, prediction_tensor, fitness in historical_samples:
                            if samples_created >= num_actual_inject:
                                break

                            # Apply random mutation to the input
                            # On subsequent cycles, apply multiple mutations for more variation
                            mutated_input = input_tensor
                            num_mutations = min(cycle_num, 3)  # Apply 1-3 mutations based on cycle
                            for _ in range(num_mutations):
                                mutated_input = self._apply_random_mutation(mutated_input, mutation_strategies)

                            # Keep the prediction as-is (will be re-evaluated in next generation)
                            injected_samples.append((mutated_input, prediction_tensor))
                            samples_created += 1

                    # Combine
                    top_k_population = kept_samples + injected_samples

                    self.injection_count += 1
                    self.total_injected_samples += samples_created

                    # Print injection summary
                    if num_cycles > 1:
                        print(f"   ✓ Injected {samples_created} samples (augmented from {num_available} historical originals, {num_cycles} mutation cycles)")
                    else:
                        print(f"   ✓ Injected {samples_created} historical samples")

                    total_removed = sum(removal_per_class.values())
                    if len(removal_per_class) > 0:
                        removal_summary = ", ".join([f"Class {c}: {cnt}" for c, cnt in sorted(removal_per_class.items(), key=lambda x: x[1], reverse=True)[:5]])
                        print(f"     → Removed {total_removed} total from {len(removal_per_class)} dominant classes")
                        print(f"     → Breakdown: {removal_summary}")
                        print(f"     → New population size: {len(top_k_population)} (was {len(top_k_with_info)})")
                    else:
                        print(f"     → No samples removed from dominant classes")

                    # OPTION 1 FIX: Fill deficit to maintain population_size=k
                    # If population shrank after rebalancing, generate additional mutated samples
                    current_size = len(top_k_population)
                    deficit = k - current_size
                    if deficit > 0:
                        print(f"   🔧 Population deficit detected: {current_size}/{k}")
                        print(f"   🔧 Generating {deficit} additional mutated samples to maintain population_size...")

                        # Use available samples as parents for mutation
                        parent_pool = [sample for sample, _ in top_k_population]
                        device = parent_pool[0].device

                        # Define mutation strategies
                        mutation_strategies = ['perlin_warp', 'color_shift', 'swirl', 'organic_mix',
                                              'kaleidoscope', 'spectral_shift', 'smooth_noise',
                                              'geometric', 'photometric', 'gradient_blend']

                        additional_samples = []
                        for i in range(deficit):
                            # Apply random mutation to a random parent
                            mutated_input = random.choice(parent_pool)
                            # Apply 1-2 mutations for diversity
                            num_mutations = random.randint(1, 2)
                            for _ in range(num_mutations):
                                mutated_input = self._apply_random_mutation(mutated_input, mutation_strategies)

                            # Re-evaluate with model to get prediction
                            with torch.no_grad():
                                mutated_batch = mutated_input.unsqueeze(0)
                                prediction = self.model(mutated_batch)
                                prediction_tensor = prediction.squeeze(0).detach()

                            additional_samples.append((mutated_input, prediction_tensor))

                        # Add to population
                        top_k_population.extend(additional_samples)
                        print(f"   ✓ Added {deficit} mutated samples, new size: {len(top_k_population)}")

                        del additional_samples, parent_pool

                    # Cleanup
                    del historical_samples, kept_samples, injected_samples, top_k_with_info, top_k_predictions, top_k_classes
                    del dominant_samples, other_samples, removal_per_class, dominant_by_class, kept_dominant_samples
                else:
                    print(f"   ⚠️ No historical samples available for injection (class_best_generation may not be populated yet)")

            # Clear fitness data
            del fitnesses, top_k_fitnesses
            gc.collect()

            # CRITICAL: Clear the FULL population from memory BEFORE mutation
            # We only need the selected top-k samples for mutation
            storage_type = "GPU VRAM" if use_gpu and torch.cuda.is_available() else "CPU RAM"
            print(f"  Clearing generation {generation} full population ({len(population)} samples) from {storage_type}, keeping top-{k}...")
            del population
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Update archive for novelty/diversity tracking
            # CRITICAL: Keep archive on GPU to match population device
            device = top_k_population[0][0].device if len(top_k_population) > 0 else self.device
            best_images = [p[0].detach().to(device) for p in top_k_population[:100]]
            self.archive.extend(best_images)
            if len(self.archive) > self.archive_size:
                self.archive = self.archive[-self.archive_size:]
            del best_images

            # Mutation: use bandit if enabled, otherwise use standard mutation
            if self.use_bandit:
                # Select mutation strategies using bandit
                n_offspring = population_size - len(top_k_population)
                strategy_allocation = self.bandit.select_strategies(n_offspring, generation)

                # Apply mutations
                new_population, strategy_sample_map = adaptive_bandit_mutation(
                    top_k_population, population_size, search_spread,
                    generation, generations, strategy_allocation
                )

                # Store map for reward calculation next generation
                self.strategy_sample_map_history.append(strategy_sample_map)

                # Print bandit status periodically
                if generation > 0 and generation % 5 == 0:
                    self.bandit.print_status(generation)
            else:
                new_population = improved_mutation(top_k_population, population_size, search_spread, generation)

            # SAFETY CHECK: Ensure new_population is exactly population_size
            actual_size = len(new_population)
            if actual_size != population_size:
                print(f"   ⚠️ WARNING: Mutation produced {actual_size} samples, expected {population_size}")

                if actual_size < population_size:
                    # Need to add more samples
                    deficit = population_size - actual_size
                    print(f"   🔧 Adding {deficit} samples via mutation to reach target size...")

                    device = new_population[0].device if len(new_population) > 0 else self.device
                    mutation_strategies = ['perlin_warp', 'color_shift', 'swirl', 'organic_mix',
                                          'kaleidoscope', 'spectral_shift', 'smooth_noise',
                                          'geometric', 'photometric', 'gradient_blend']

                    for _ in range(deficit):
                        parent = random.choice(new_population)
                        mutated = self._apply_random_mutation(parent, mutation_strategies)
                        new_population.append(mutated)

                    print(f"   ✓ Population size corrected: {len(new_population)}")

                elif actual_size > population_size:
                    # Too many samples, trim excess (keep best if we have fitness info, otherwise random)
                    excess = actual_size - population_size
                    print(f"   🔧 Removing {excess} excess samples...")
                    new_population = new_population[:population_size]
                    print(f"   ✓ Population size corrected: {len(new_population)}")

            # Clear top_k after mutation
            del top_k_population
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Generate new population (this also saves to disk)
            population = self.predict_and_create_proxy_dataset(new_population, generation + 1, generations)

            # Clear intermediate data
            del new_population
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # CRITICAL: If using disk-backed mode, clear the new population from memory after it's saved
            if use_disk_population and not keep_population_in_ram and generation < generations - 1:
                print(f"🗑️  Disk-backed mode: Clearing generation {generation + 1} from {storage_type} (saved on disk)")
                del population
                population = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"  Memory cleared. Will reload next iteration if needed.")

            unique_classes = len(class_counts)
            coverage_str = ', '.join([f"{i}:{class_counts.get(i, 0)}" for i in range(self.num_of_classes)])

            total_samples = sum(class_counts.values())
            max_class = max(class_counts, key=class_counts.get) if class_counts else -1
            max_class_pct = (class_counts[max_class] / total_samples * 100) if total_samples > 0 else 0
            min_count = min(class_counts.values()) if class_counts else 0

            finish_time = time.time()
            print(f"Gen {generation}: Fitness={fitness_avg:.4f}, "
                  f"Classes={unique_classes}/{self.num_of_classes} (max:{max_class_pct:.1f}%, min:{min_count}), "
                  f"Archive={len(self.archive)}, Time={finish_time-start_time:.2f}s")
            if generation < 10 or generation % 5 == 0:
                print(f"  Distribution: [{coverage_str}]")

            # Print memory brain status periodically
            if self.enable_multipath and generation > 0 and generation % 10 == 0:
                print(self.generation_memory.get_status_report(generation))

        # CRITICAL: If using disk-backed mode and population was cleared, reload the final generation
        if use_disk_population and not keep_population_in_ram and population is None:
            print("\n📂 Loading final generation from disk for return...")
            file_path = f"{directory}/Toward_proxy_dataset_confidence_{original_gen_target}_batch_{generations}"
            population = load_population_from_disk(file_path, save_mode=save_mode, use_gpu=use_gpu)
            if population is not None:
                print(f"  Loaded final generation: {len(population)} samples")

        # Final multi-path exploration summary
        if self.enable_multipath:
            print(f"\n{'='*80}")
            print(f"🧠 MULTI-PATH EXPLORATION SUMMARY")
            print(f"{'='*80}")
            print(f"Total historical injections: {self.injection_count}")
            print(f"Total samples injected: {self.total_injected_samples}")
            print(f"Classes discovered: {len(self.generation_memory.class_last_seen)}/{self.num_of_classes}")
            print(self.generation_memory.get_status_report(generations))

        return population

# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    # For Food101 10-class subset, load the model from checkpoint
    CHECKPOINT_PATH = str(repo_config.CHECKPOINTS_ROOT / 'food101_10' / 'best.pt')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        print(f"GPU Memory before loading: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print("Loading victim model (ConvNeXt-Base for Food101 10-class from checkpoint)...")
    victim_model = ConvNeXtVictim(NUM_CLASSES, checkpoint_path=CHECKPOINT_PATH)

    victim_model.to(device)
    victim_model.eval()

    print(f"Model: ConvNeXt-Base fine-tuned on Food101 10-class subset (from checkpoint)")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Number of classes: {NUM_CLASSES}")
    print(f"Selected classes: {SELECTED_CLASSES}")
    print(f"Normalization: ImageNet (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])")

    config = Config.instance
    k = config["k"]
    epsilon = config["epsilon"]
    population_size = config["population_size"]
    generations = config["generations"]
    search_spread = config["search_spread"]

    print("\n" + "="*60)
    print("STARTING IMAGE GENERATION - Food101 10-Class (Multi-Armed Bandit + Psychedelic)")
    print("="*60)
    print(f"Population size: {population_size}")
    print(f"Selection size (k): {k}")
    print(f"Generations: {generations}")
    print(f"Search spread: {search_spread}")
    print(f"Epsilon: {epsilon}")
    print("="*60 + "\n")

    diversity_weight = config.get("diversity_weight", 0.3)
    novelty_weight = config.get("novelty_weight", 0.2)
    class_balance_weight = config.get("class_balance_weight", 0.5)
    use_bandit = config.get("use_bandit", False)
    enable_multipath = config.get("enable_multipath", True)

    print(f"Diversity weight: {diversity_weight}")
    print(f"Novelty weight: {novelty_weight}")
    print(f"Class balance weight: {class_balance_weight}")
    print(f"Multi-Armed Bandit: {'ENABLED' if use_bandit else 'DISABLED'}")
    if use_bandit:
        bandit_algorithm = config.get("bandit_algorithm", "ucb")
        print(f"  Bandit algorithm: {bandit_algorithm.upper()}")
    print(f"Multi-path exploration: {'ENABLED' if enable_multipath else 'DISABLED'}")
    if enable_multipath:
        minimum_generation = config.get("multipath_minimum_generation", 3)
        dominance_multiplier = config.get("multipath_dominance_multiplier", 3.0)
        missing_threshold = config.get("multipath_missing_threshold", 5)
        injection_ratio = config.get("multipath_injection_ratio", 0.10)
        expected_pct = 100.0 / NUM_CLASSES
        threshold_pct = expected_pct * dominance_multiplier
        print(f"  Start checking from generation: {minimum_generation}")
        print(f"  Dominance multiplier: {dominance_multiplier}x (triggers at {threshold_pct:.1f}%, expected is {expected_pct:.1f}%)")
        print(f"  Missing class threshold: {missing_threshold} generations (class not seen for {missing_threshold}+ gens)")
        print(f"  Injection ratio: {injection_ratio:.0%}")
    print("="*60 + "\n")

    # Number of classes will be inferred from prediction tensor shape
    num_classes_param = 0

    if enable_multipath:
        print("🔍 Multi-path exploration: will infer class count from predictions")

    ga = ImageGenerationGA(victim_model, num_classes_param, "Food101_10class_ConvNeXtSurrogate_Food101_10",
                          use_bandit=use_bandit, enable_multipath=enable_multipath)

    print(f"Starting evolutionary algorithm...")
    print(f"  Diversity weight: {diversity_weight}, Novelty weight: {novelty_weight}, Class balance weight: {class_balance_weight}")
    print(f"  Number of classes: will be inferred from model output")

    final_population = ga.run_genetic_algorithm(generations, k, epsilon, population_size, search_spread,
                                                diversity_weight=diversity_weight, novelty_weight=novelty_weight)

    print(f"\nTotal queries: {ga.query_counter}")

    data_directory = config["data_directory"]

    # Include diversity/novelty/class_balance weights in output path
    # Add _psychedelic_bandit suffix if using bandit
    bandit_suffix = "_psychedelic_bandit" if use_bandit else ""
    output_folder = f"{data_directory}/Food101_10class_ConvNeXtSurrogate_Food101_10_{population_size}_k{k}_spread{search_spread}_div{diversity_weight}_nov{novelty_weight}_bal{class_balance_weight}{bandit_suffix}/{generations}_generations"

    print("\n" + "="*60)
    print("IMAGE GENERATION COMPLETE - Food101 10-Class (Multi-Armed Bandit + Psychedelic)")
    print("="*60)
    print(f"Generated {generations + 1} generations of images")
    print(f"Output directory: {output_folder}")
    print(f"Total queries to victim model: {ga.query_counter}")
    print("="*60)
