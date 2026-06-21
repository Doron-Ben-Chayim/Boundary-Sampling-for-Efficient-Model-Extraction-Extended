"""
Enhancement T — Psychedelic Mutations + Multi-Armed Bandit.

11 diverse mutation operators that perturb a parent image to create a child.
A multi-armed bandit picks which operator to apply at each step, learning
which ones currently produce the best children.

Operators implemented (this file):
  - gaussian_noise     - simple additive noise (baseline)
  - perlin_warp        - smooth Perlin-noise field warps the image
  - swirl_transform    - polar-coordinate swirl around a center
  - organic_region_mix - replaces blob-shaped regions with another image
  - kaleidoscope_mutation - mirrors a sector across the image radially
  - spectral_shift     - rotation/scaling in frequency domain (FFT)
  (additional simple operators: crop_and_resize, generation_aware_noise,
   color_shift, etc. — applied by MutationStrategyBandit internally)

The MutationStrategyBandit class wraps an exploration policy (UCB, Thompson
sampling, or epsilon-greedy) over the mutation operators, and learns which
ones are producing high-fitness children at each phase of evolution.

Source: extracted byte-for-byte from scripts/generate_food101.py
        (the canonical "large-resolution" version; hash a06963fc6c76 for
        MutationStrategyBandit, same as oxford_pets and pathmnist).
        The cifar10 and cifar100 generate scripts have a "small-resolution"
        variant (hash e8e81c6d7cce) that is functionally equivalent.

Used in the paper at Tables 9, 11, 12 (cifar100/food101 columns), 13, 15.
"""
import logging
import math
import random
from collections import defaultdict, deque
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

# adaptive_bandit_mutation (lifted from generate_food101.py) references these:
from bam.enhancements._image_ops import denormalize_from_model, normalize_for_model

logger = logging.getLogger(__name__)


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


# =============================================================================
# Additional helpers & mutation operators
# (extracted from scripts/generate_food101.py, same source as the above class)
# =============================================================================

import torchvision.transforms.functional as TF
from scipy.ndimage import gaussian_filter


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



# ============================================================================
# Functions lifted from canonical generate scripts (Phase J)
# Each is byte-for-byte from its source; hashes recorded for verification.
# ============================================================================

# Lifted from scripts/legacy/generate_food101.py (hash: bf88c594, 50 lines)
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


# Lifted from scripts/legacy/generate_food101.py (hash: 69a5a25a, 125 lines)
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
