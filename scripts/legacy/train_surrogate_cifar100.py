#!/usr/bin/env python3
"""
Train CIFAR-100 Surrogate Model (ResNet for 32x32)

This script trains a surrogate model on boundary samples extracted from the CIFAR-100 victim model.

Model Architecture:
- Modified ResNet for 32x32 images (no initial downsampling, smaller kernel)
- 100 classes: CIFAR-100 categories
- 32x32 images: Native CIFAR resolution

Key Design Choices for 32x32 images:
- Uses 3x3 initial conv instead of 7x7 (standard CIFAR modification)
- No initial max pooling (would reduce 32x32 too aggressively)
- Heavy regularization: dropout, weight decay, label smoothing, augmentation

Usage:
    python train_Cifar100_surrogate_resnet50.py --data_dir /path/to/data
    python train_Cifar100_surrogate_resnet50.py --data_dir /path/to/data --epochs 50 --batch_size 256
"""

import argparse
import bisect
import gc
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import config

# CIFAR normalization
CIFAR_MEAN = [0.5071, 0.4867, 0.4408]
CIFAR_STD = [0.2675, 0.2565, 0.2761]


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

        # Residual layers - each reduces spatial dimension by 2x (except first)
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


def resnet18_cifar(num_classes=100, dropout_rate=0.0, fc_dropout=0.5):
    """ResNet-18 for CIFAR (32x32 images)."""
    return ResNetCIFAR(BasicBlock, [2, 2, 2, 2], num_classes, dropout_rate, fc_dropout)


def resnet34_cifar(num_classes=100, dropout_rate=0.0, fc_dropout=0.5):
    """ResNet-34 for CIFAR (32x32 images)."""
    return ResNetCIFAR(BasicBlock, [3, 4, 6, 3], num_classes, dropout_rate, fc_dropout)


def resnet50_cifar(num_classes=100, dropout_rate=0.0, fc_dropout=0.5):
    """ResNet-50 for CIFAR (32x32 images)."""
    return ResNetCIFAR(Bottleneck, [3, 4, 6, 3], num_classes, dropout_rate, fc_dropout)


def resnet101_cifar(num_classes=100, dropout_rate=0.0, fc_dropout=0.5):
    """ResNet-101 for CIFAR (32x32 images)."""
    return ResNetCIFAR(Bottleneck, [3, 4, 23, 3], num_classes, dropout_rate, fc_dropout)


class Cifar100ExtractedDataset(Dataset):
    """
    Load boundary samples generated by genetic algorithm for CIFAR-100.

    OPTIMIZED VERSION: Uses memory-mapped files with ChunkedBatchSampler.
    The sampler groups samples from the same file together, so mmap access
    is sequential (fast) rather than random (slow).

    The data consists of:
    - Input images: normalized samples, shape (N, 1, 3, 32, 32) or (N, 3, 32, 32)
    - Labels: logits (raw model outputs), shape (N, 1, 100) or (N, 100)

    Files follow naming pattern:
    - Toward_proxy_dataset_confidence_100_batch_{i}_chunk{j}_input.npy
    - Toward_proxy_dataset_confidence_100_batch_{i}_chunk{j}_labels.npy
    """

    def __init__(self, data_dir, max_files=None, augment=False):
        """
        Args:
            data_dir: Directory containing the .npy files
            max_files: Limit number of file pairs to use
            augment: Whether to apply data augmentation
        """
        self.data_dir = data_dir
        self.augment = augment
        file_list = os.listdir(data_dir)

        # Get all input and label files
        all_input_files = sorted([x for x in file_list if "_input.npy" in x])
        all_label_files = sorted([x for x in file_list if "_labels.npy" in x])

        print(f"Found {len(all_input_files)} input files and {len(all_label_files)} label files")

        # Extract batch and chunk numbers to pair files correctly
        def parse_filename(filename):
            """Extract batch number and chunk number from filename."""
            parts = filename.split('_batch_')
            if len(parts) > 1:
                rest = parts[1]
                batch_chunk = rest.split('_chunk')
                try:
                    batch_num = int(batch_chunk[0])
                    if len(batch_chunk) > 1:
                        chunk_str = batch_chunk[1].split('_')[0]
                        chunk_num = int(chunk_str)
                        return (batch_num, chunk_num)
                except ValueError:
                    pass
            return None

        # Build dictionaries mapping (batch, chunk) -> filename
        input_files_dict = {}
        label_files_dict = {}

        for f in all_input_files:
            key = parse_filename(f)
            if key is not None:
                input_files_dict[key] = f

        for f in all_label_files:
            key = parse_filename(f)
            if key is not None:
                label_files_dict[key] = f

        # Only use (batch, chunk) pairs with both input and label files
        complete_keys = sorted(set(input_files_dict.keys()) & set(label_files_dict.keys()))

        self.data_list = [input_files_dict[key] for key in complete_keys]
        self.labels_list = [label_files_dict[key] for key in complete_keys]

        print(f"Using {len(self.data_list)} complete pairs (all batches and chunks)")

        # Limit files if specified
        if max_files is not None:
            self.data_list = self.data_list[:max_files]
            self.labels_list = self.labels_list[:max_files]
            print(f"Limited to {max_files} files")

        # Detect actual samples per file (they may vary)
        print("Detecting file sizes...")
        self.file_sizes = []
        self.cumulative_sizes = [0]

        for data_file in self.data_list:
            file_path = os.path.join(self.data_dir, data_file)
            # Fast shape detection: only read header without loading data
            with open(file_path, 'rb') as f:
                version = np.lib.format.read_magic(f)
                shape, fortran_order, dtype = np.lib.format._read_array_header(f, version)
                file_size = shape[0]  # First dimension is number of samples
            self.file_sizes.append(file_size)
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + file_size)

        total_samples = self.cumulative_sizes[-1]
        print(f"File sizes range: {min(self.file_sizes)} to {max(self.file_sizes)} samples")
        print(f"Total samples: {total_samples:,}")
        print("Using memory-mapped files (low RAM, sequential access via ChunkedBatchSampler)")

        # Memory-mapped file cache (lightweight - only file handles, not data)
        self._mmap_cache = {}

    def __len__(self):
        return self.cumulative_sizes[-1]

    def _get_mmap(self, file_idx):
        """Get or create memory-mapped arrays for a file."""
        if file_idx not in self._mmap_cache:
            data_file = os.path.join(self.data_dir, self.data_list[file_idx])
            labels_file = os.path.join(self.data_dir, self.labels_list[file_idx])
            self._mmap_cache[file_idx] = (
                np.load(data_file, mmap_mode='r'),
                np.load(labels_file, mmap_mode='r')
            )
        return self._mmap_cache[file_idx]

    def __getitem__(self, idx):
        # Use binary search to find which file contains this index
        file_idx = bisect.bisect_right(self.cumulative_sizes, idx) - 1
        sample_idx = idx - self.cumulative_sizes[file_idx]

        data, labels = self._get_mmap(file_idx)

        sample_data = data[sample_idx]
        sample_labels = labels[sample_idx]

        # Convert to float32 if needed
        if sample_data.dtype == np.float16:
            sample_data = sample_data.astype(np.float32)
        else:
            sample_data = np.array(sample_data, dtype=np.float32)

        if sample_labels.dtype == np.float16:
            sample_labels = sample_labels.astype(np.float32)
        else:
            sample_labels = np.array(sample_labels, dtype=np.float32)

        # Remove extra dimensions if present (e.g., (1, 3, 32, 32) -> (3, 32, 32))
        if sample_data.ndim == 4 and sample_data.shape[0] == 1:
            sample_data = np.squeeze(sample_data, 0)
        if sample_labels.ndim == 2 and sample_labels.shape[0] == 1:
            sample_labels = np.squeeze(sample_labels, 0)

        # Apply augmentation during training
        if self.augment:
            sample_data = self._augment(sample_data)

        return torch.from_numpy(sample_data), torch.from_numpy(sample_labels)

    def _augment(self, img):
        """Apply data augmentation to reduce overfitting."""
        # Random horizontal flip
        if random.random() > 0.5:
            img = np.flip(img, axis=2).copy()

        # Random crop (pad and crop back to 32x32)
        if random.random() > 0.5:
            pad = 4
            padded = np.pad(img, ((0, 0), (pad, pad), (pad, pad)), mode='reflect')
            h_offset = random.randint(0, 2 * pad)
            w_offset = random.randint(0, 2 * pad)
            img = padded[:, h_offset:h_offset + 32, w_offset:w_offset + 32].copy()

        return img


class Cifar100TestDataset(Dataset):
    """
    Load CIFAR-100 test set from the raw pickle file.

    The pickle file contains:
    - 'data': numpy array of shape (10000, 3072) - flattened 32x32x3 images
    - 'fine_labels': list of 100-class labels
    - 'coarse_labels': list of 20 superclass labels
    """

    def __init__(self, pickle_path, transform=None):
        import pickle

        with open(pickle_path, 'rb') as f:
            data = pickle.load(f, encoding='bytes')

        # Data is stored as (N, 3072) -> reshape to (N, 3, 32, 32)
        self.images = data[b'data'].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        self.labels = np.array(data[b'fine_labels'])
        self.transform = transform

        print(f"Loaded {len(self.labels)} test samples from {pickle_path}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        # Apply normalization
        if self.transform:
            # Convert to tensor first, then normalize
            image = torch.from_numpy(image)
            # Normalize using CIFAR mean/std
            mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
            std = torch.tensor(CIFAR_STD).view(3, 1, 1)
            image = (image - mean) / std
        else:
            image = torch.from_numpy(image)

        return image, label


class Cifar100TrainDataset(Dataset):
    """
    Load CIFAR-100 training set from the raw pickle file.
    Used as auxiliary data to improve generalization to real images.
    """

    def __init__(self, pickle_path, augment=True):
        import pickle

        with open(pickle_path, 'rb') as f:
            data = pickle.load(f, encoding='bytes')

        # Data is stored as (N, 3072) -> reshape to (N, 3, 32, 32)
        self.images = data[b'data'].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        self.labels = np.array(data[b'fine_labels'])
        self.augment = augment

        print(f"Loaded {len(self.labels)} training samples from {pickle_path}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx].copy()
        label = self.labels[idx]

        # Apply augmentation
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                image = np.flip(image, axis=2).copy()
            # Random crop
            if random.random() > 0.5:
                pad = 4
                padded = np.pad(image, ((0, 0), (pad, pad), (pad, pad)), mode='reflect')
                h_offset = random.randint(0, 2 * pad)
                w_offset = random.randint(0, 2 * pad)
                image = padded[:, h_offset:h_offset + 32, w_offset:w_offset + 32].copy()

        # Normalize
        image = torch.from_numpy(image)
        mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
        std = torch.tensor(CIFAR_STD).view(3, 1, 1)
        image = (image - mean) / std

        return image, label


class ChunkedBatchSampler:
    """
    A batch sampler that groups samples from the same file together.
    This dramatically reduces file I/O by loading each file once and
    yielding many batches from it before moving to the next file.
    """

    def __init__(self, dataset, batch_size, shuffle=True, drop_last=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        # Get file order
        file_indices = list(range(len(self.dataset.data_list)))
        if self.shuffle:
            random.shuffle(file_indices)

        all_batches = []

        for file_idx in file_indices:
            # Get all sample indices for this file
            start_idx = self.dataset.cumulative_sizes[file_idx]
            end_idx = self.dataset.cumulative_sizes[file_idx + 1]
            sample_indices = list(range(start_idx, end_idx))

            if self.shuffle:
                random.shuffle(sample_indices)

            # Create batches from this file's samples
            for i in range(0, len(sample_indices), self.batch_size):
                batch = sample_indices[i:i + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    all_batches.append(batch)

        # Optionally shuffle the batch order (keeps samples within batch from same file)
        if self.shuffle:
            random.shuffle(all_batches)

        yield from all_batches

    def __len__(self):
        total_samples = len(self.dataset)
        if self.drop_last:
            return total_samples // self.batch_size
        return (total_samples + self.batch_size - 1) // self.batch_size


def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, use_amp, use_hard_labels, temperature):
    """Train for one epoch using hard labels with temperature scaling."""
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)

    for inputs, labels in pbar:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast('cuda', enabled=use_amp):
            outputs = model(inputs)

            if use_hard_labels:
                hard_labels = torch.argmax(labels, dim=1)
                loss = criterion(outputs, hard_labels)
            else:
                soft_labels = torch.softmax(labels / temperature, dim=1)
                loss = criterion(outputs, soft_labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        # Step scheduler after optimizer (fixes warning)
        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        _, hard_labels = torch.max(labels, 1)
        total += labels.size(0)
        correct += (predicted == hard_labels).sum().item()

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate the model on the CIFAR-100 test set."""
    model.eval()

    running_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total = 0

    for inputs, labels in tqdm(loader, desc="Validating", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)

        # Top-1 accuracy
        _, predicted = torch.max(outputs, 1)
        correct_top1 += (predicted == labels).sum().item()

        # Top-5 accuracy
        _, top5_pred = outputs.topk(5, 1, True, True)
        correct_top5 += top5_pred.eq(labels.view(-1, 1).expand_as(top5_pred)).any(dim=1).sum().item()

        total += labels.size(0)

    val_acc_top1 = correct_top1 / total
    val_acc_top5 = correct_top5 / total

    return running_loss / total, val_acc_top1, val_acc_top5


def plot_training_history(history, save_path):
    """Plot and save training history."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        epochs_range = range(1, len(history['train_loss']) + 1)

        # Loss
        axes[0].plot(epochs_range, history['train_loss'], 'b-', label='Train Loss', linewidth=2, marker='o')
        if history['val_loss'] and history['val_loss'][0] > 0:
            axes[0].plot(epochs_range, history['val_loss'], 'r-', label='Val Loss', linewidth=2, marker='s')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(epochs_range, [a * 100 for a in history['train_acc']], 'b-',
                     label='Train Acc', linewidth=2, marker='o')
        if history['val_acc_top1'] and history['val_acc_top1'][0] > 0:
            axes[1].plot(epochs_range, [a * 100 for a in history['val_acc_top1']], 'r-',
                         label='Val Acc@1', linewidth=2, marker='s')
            axes[1].plot(epochs_range, [a * 100 for a in history['val_acc_top5']], 'g-',
                         label='Val Acc@5', linewidth=2, marker='^')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        # Learning Rate
        axes[2].plot(epochs_range, history['lr'], 'g-', linewidth=2, marker='o')
        axes[2].set_xlabel('Epoch', fontsize=12)
        axes[2].set_ylabel('Learning Rate', fontsize=12)
        axes[2].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Plot saved to: {save_path}")
    except ImportError:
        print("matplotlib not available, skipping plot generation")


def main():
    parser = argparse.ArgumentParser(description='Train CIFAR-100 Surrogate Model (ResNet for 32x32)')

    # Data directory (has default for convenience)
    parser.add_argument('--data_dir', type=str,
                        default=str(config.GENERATIONS_ROOT / 'CIFAR100_ViT_ImageNet_40000_k10000_spread20_div0.5_nov0.5_bal15.0_psychedelic_bandit' / '100_generations'),
                        help='Path to directory containing extracted samples')

    # Model configuration
    parser.add_argument('--model', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50', 'resnet101'],
                        help='Model architecture (default: resnet50)')
    parser.add_argument('--image_size', type=int, default=32,
                        help='Image size (default: 32 for CIFAR)')
    parser.add_argument('--num_classes', type=int, default=100,
                        help='Number of classes (default: 100 for CIFAR-100)')
    parser.add_argument('--dropout_rate', type=float, default=0.2,
                        help='Dropout rate in residual blocks (default: 0.2)')
    parser.add_argument('--fc_dropout', type=float, default=0.6,
                        help='Dropout rate before final FC layer (default: 0.6)')

    # Paths
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints/Cifar100Surrogate_ResNet',
                        help='Directory to save checkpoints')
    parser.add_argument('--cifar100_test_file', type=str,
                        default=str(config.CIFAR100_DIR / 'cifar-100-python' / 'test'),
                        help='Path to CIFAR-100 test pickle file for validation')

    # Training parameters
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size (default: 256)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate (default: 5e-4)')
    parser.add_argument('--weight_decay', type=float, default=1e-1,
                        help='Weight decay (default: 1e-1, high to prevent overfitting)')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Warmup epochs (default: 5)')
    parser.add_argument('--label_smoothing', type=float, default=0.3,
                        help='Label smoothing (default: 0.3)')

    # Knowledge distillation
    parser.add_argument('--temperature', type=float, default=4.0,
                        help='Temperature for soft labels (default: 4.0)')
    parser.add_argument('--use_soft_labels', action='store_true',
                        help='Use soft labels instead of hard labels')

    # Data options
    parser.add_argument('--max_data_files', type=int, default=None,
                        help='Limit number of file pairs to use')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers (default: 4)')
    parser.add_argument('--augment', action='store_true', default=True,
                        help='Apply data augmentation (default: True)')
    parser.add_argument('--no_augment', action='store_true',
                        help='Disable data augmentation')

    # Early stopping
    parser.add_argument('--early_stop_patience', type=int, default=10,
                        help='Early stopping patience (default: 10)')
    parser.add_argument('--early_stop_min_delta', type=float, default=0.002,
                        help='Minimum improvement threshold (default: 0.002)')

    # Other options
    parser.add_argument('--no_amp', action='store_true',
                        help='Disable mixed precision training')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from checkpoint')
    parser.add_argument('--no_validation', action='store_true',
                        help='Skip validation')

    args = parser.parse_args()

    # Handle augment flag
    use_augment = args.augment and not args.no_augment

    # Print configuration
    print("=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"  Data Directory: {args.data_dir}")
    print(f"  Model: {args.model} (CIFAR variant for 32x32)")
    print(f"  Image Size: {args.image_size}x{args.image_size}")
    print(f"  Classes: {args.num_classes}")
    print(f"  Block Dropout: {args.dropout_rate}")
    print(f"  FC Dropout: {args.fc_dropout}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Weight Decay: {args.weight_decay}")
    print(f"  Label Smoothing: {args.label_smoothing}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Use Hard Labels: {not args.use_soft_labels}")
    print(f"  Data Augmentation: {use_augment}")
    print(f"  Max Data Files: {args.max_data_files}")
    print(f"  Num Workers: {args.num_workers}")
    print(f"  Early Stop Patience: {args.early_stop_patience}")
    print(f"  Mixed Precision: {not args.no_amp}")
    print("=" * 60)

    # Setup
    use_amp = not args.no_amp
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load training dataset
    print("\n" + "=" * 60)
    print("LOADING EXTRACTED DATASET")
    print("=" * 60)

    dataset = Cifar100ExtractedDataset(args.data_dir, max_files=args.max_data_files, augment=use_augment)

    # Use chunked batch sampler for efficient file access
    batch_sampler = ChunkedBatchSampler(dataset, args.batch_size, shuffle=True, drop_last=False)

    dataloader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    print(f"\nDataLoader created:")
    print(f"  Batches per epoch: {len(dataloader):,}")
    print(f"  Total samples: {len(dataset):,}")

    # Load validation dataset
    val_loader = None
    val_dataset = None
    if not args.no_validation:
        print("\nLoading CIFAR-100 test dataset for validation...")
        try:
            val_dataset = Cifar100TestDataset(
                pickle_path=args.cifar100_test_file,
                transform=True  # Apply normalization
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )

            print(f"  Validation samples: {len(val_dataset):,}")
            print(f"  Validation batches: {len(val_loader)}")
        except Exception as e:
            print(f"Warning: Could not load validation dataset: {e}")
            print("Training will proceed without validation.")

    # Create model
    print("\n" + "=" * 60)
    print("CREATING SURROGATE MODEL")
    print("=" * 60)

    model_builders = {
        'resnet18': resnet18_cifar,
        'resnet34': resnet34_cifar,
        'resnet50': resnet50_cifar,
        'resnet101': resnet101_cifar,
    }

    model = model_builders[args.model](
        num_classes=args.num_classes,
        dropout_rate=args.dropout_rate,
        fc_dropout=args.fc_dropout
    )
    model = model.to(device)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel: {args.model} (CIFAR variant)")
    print(f"  Total parameters: {total_params / 1e6:.2f}M")
    print(f"  Trainable parameters: {trainable_params / 1e6:.2f}M")

    # Training setup
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )

    total_steps = len(dataloader) * args.epochs
    warmup_steps = len(dataloader) * args.warmup_epochs

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return max(0.01, 0.5 * (1 + np.cos(progress * np.pi)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler('cuda', enabled=use_amp)

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc_top1': [],
        'val_acc_top5': [],
        'lr': []
    }

    best_val_acc = 0.0
    start_epoch = 0

    # Resume from checkpoint
    checkpoint_path = checkpoint_dir / 'checkpoint.pth'
    if args.resume and checkpoint_path.exists():
        print("\nResuming training from checkpoint...")
        checkpoint = torch.load(checkpoint_path)

        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])

        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        history = checkpoint.get('history', history)
        print(f"Resumed from epoch {start_epoch}")

    # Training loop
    print("\n" + "=" * 60)
    print(f"STARTING TRAINING - {args.epochs} EPOCHS")
    print("=" * 60)
    print(f"Training samples: {len(dataset):,}")
    if val_loader:
        print(f"Validation samples: {len(val_dataset):,}")
    print(f"Batches per epoch: {len(dataloader):,}")
    print("=" * 60 + "\n")

    best_val_acc_for_early_stop = 0.0
    epochs_without_improvement = 0

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        train_loss, train_acc = train_epoch(
            model, dataloader, criterion, optimizer, scheduler, scaler, device,
            use_amp, not args.use_soft_labels, args.temperature
        )

        if val_loader is not None:
            val_loss, val_acc_top1, val_acc_top5 = validate(model, val_loader, criterion, device)
        else:
            val_loss, val_acc_top1, val_acc_top5 = 0.0, 0.0, 0.0

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc_top1'].append(val_acc_top1)
        history['val_acc_top5'].append(val_acc_top5)
        history['lr'].append(current_lr)

        print(f"Epoch {epoch+1:3d}/{args.epochs} | "
              f"Time: {epoch_time:.1f}s | "
              f"LR: {current_lr:.6f} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Train Acc: {100*train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc@1: {100*val_acc_top1:.2f}% | "
              f"Val Acc@5: {100*val_acc_top5:.2f}%")

        # Save checkpoint
        model_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()

        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_acc_top1': val_acc_top1,
            'val_acc_top5': val_acc_top5,
            'best_val_acc': best_val_acc,
            'history': history,
        }

        torch.save(checkpoint, checkpoint_dir / 'checkpoint.pth')

        # Save best model
        if val_acc_top1 > best_val_acc:
            best_val_acc = val_acc_top1
            torch.save(checkpoint, checkpoint_dir / 'best_model.pth')
            print(f"   * New best model! Val Acc@1: {100*val_acc_top1:.2f}%")

        # Early stopping
        if val_acc_top1 > best_val_acc_for_early_stop + args.early_stop_min_delta:
            best_val_acc_for_early_stop = val_acc_top1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            print(f"   No improvement for {epochs_without_improvement}/{args.early_stop_patience} epochs")

        if epochs_without_improvement >= args.early_stop_patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            print(f"Best validation accuracy: {100*best_val_acc:.2f}%")
            break

        if (epoch + 1) % 5 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best Validation Accuracy (Top-1): {100*best_val_acc:.2f}%")
    print(f"Total Epochs Trained: {epoch+1}")
    print(f"Checkpoints saved to: {checkpoint_dir}")

    # Plot training history
    plot_training_history(history, checkpoint_dir / 'training_history.png')

    # Final evaluation
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)

    print("\nLoading best model...")
    best_checkpoint = torch.load(checkpoint_dir / 'best_model.pth', weights_only=False)

    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(best_checkpoint['model_state_dict'])
    else:
        model.load_state_dict(best_checkpoint['model_state_dict'])

    print(f"Loaded best model from epoch {best_checkpoint['epoch']}")

    if val_loader is not None:
        print("\nRunning final validation...")
        val_loss, val_acc_top1, val_acc_top5 = validate(model, val_loader, criterion, device)
        print(f"\nFinal Results:")
        print(f"   Validation Loss: {val_loss:.4f}")
        print(f"   Validation Accuracy (Top-1): {100*val_acc_top1:.2f}%")
        print(f"   Validation Accuracy (Top-5): {100*val_acc_top5:.2f}%")

    # Save inference-ready model
    print("\nSaving inference-ready model...")

    model_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()

    inference_checkpoint = {
        'model_state_dict': model_state,
        'model_name': args.model,
        'num_classes': args.num_classes,
        'image_size': args.image_size,
        'val_acc_top1': val_acc_top1 if val_loader else None,
        'val_acc_top5': val_acc_top5 if val_loader else None,
        'cifar_mean': CIFAR_MEAN,
        'cifar_std': CIFAR_STD,
    }

    torch.save(inference_checkpoint, checkpoint_dir / f'cifar100_surrogate_{args.model}.pth')
    print(f"Saved to: {checkpoint_dir / f'cifar100_surrogate_{args.model}.pth'}")

    # Training summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"\nModel Configuration:")
    print(f"  Model: {args.model} (CIFAR variant)")
    print(f"  Image Size: {args.image_size}")
    print(f"  Classes: {args.num_classes}")
    print(f"  Parameters: {total_params / 1e6:.2f}M")

    print(f"\nTraining Configuration:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Weight Decay: {args.weight_decay}")
    print(f"  Label Smoothing: {args.label_smoothing}")
    print(f"  Data Augmentation: {use_augment}")
    print(f"  Mixed Precision: {use_amp}")

    print(f"\nDataset:")
    print(f"  Training Samples: {len(dataset):,}")
    if val_loader:
        print(f"  Validation Samples: {len(val_dataset):,}")
    print(f"  Batch Files: {len(dataset.data_list)}")

    print(f"\nResults:")
    print(f"  Best Validation Accuracy (Top-1): {100*best_val_acc:.2f}%")
    print(f"  Final Training Loss: {history['train_loss'][-1]:.4f}")
    print(f"  Final Training Acc: {100*history['train_acc'][-1]:.2f}%")

    print(f"\nSaved Files:")
    print(f"  Checkpoint: {checkpoint_dir / 'checkpoint.pth'}")
    print(f"  Best Model: {checkpoint_dir / 'best_model.pth'}")
    print(f"  Inference Model: {checkpoint_dir / f'cifar100_surrogate_{args.model}.pth'}")
    print(f"  Training Plot: {checkpoint_dir / 'training_history.png'}")
    print("=" * 60)


if __name__ == '__main__':
    main()
