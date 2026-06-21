"""
Dataset-specific image loading + normalization for the unified BAM.

Each dataset has its own resolution and normalization stats. This module
provides:

  - `make_loader_for_dataset(cfg)` — returns (load_image, normalize) callables
    for one-at-a-time image loading.
  - `parallel_load_images(paths, load_image_fn, num_workers=4)` — uses a
    ThreadPoolExecutor to load multiple images in parallel. Significant speedup
    on multi-core machines when the image-loading step is I/O bound (which
    it is for high-resolution datasets like Food-101 at 512x512).

Used by `bam.attack.BAM._initial_population_generator` when seeding from
a directory of real images.

The parallel loader is lifted from scripts/legacy/generate_food101.py
(ThreadPoolExecutor pattern used 8 times in that script).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from torchvision import transforms

from bam.datasets import DatasetConfig


def make_loader_for_dataset(cfg: DatasetConfig) -> Tuple[Callable, Callable]:
    """Return (load_image, normalize) callables wired to a dataset's settings.

    - `load_image(path: Path) -> torch.Tensor` loads + resizes to (3, H, W)
      in [0, 1] range. Returns None on load failure.
    - `normalize(batch: torch.Tensor) -> torch.Tensor` applies dataset
      normalization (mean/std subtraction). Input shape: (N, 3, H, W).
    """
    image_size = cfg.image_size
    mean = torch.tensor(cfg.normalize_mean).view(1, 3, 1, 1)
    std = torch.tensor(cfg.normalize_std).view(1, 3, 1, 1)

    # Build a torchvision pipeline: load → resize → center crop → tensor in [0,1]
    pipeline = transforms.Compose([
        transforms.Resize(image_size + image_size // 8),  # 256 for 224, 36 for 32
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),  # uint8 (H,W,C) → float32 (C,H,W) in [0,1]
    ])

    def load_image(path: Path):
        try:
            from PIL import Image
            img = Image.open(str(path)).convert("RGB")
            return pipeline(img)  # (3, H, W) in [0,1]
        except Exception:
            return None

    def normalize(batch: torch.Tensor) -> torch.Tensor:
        return (batch - mean.to(batch.device)) / std.to(batch.device)

    return load_image, normalize


def parallel_load_images(
    paths: List[Path],
    load_image_fn: Callable[[Path], torch.Tensor],
    num_workers: int = 4,
) -> List[Optional[torch.Tensor]]:
    """Load a list of images in parallel using a thread pool.

    Returns a list aligned with `paths`: each element is the loaded tensor,
    or None if loading failed.

    `num_workers=4` is the value used by the original generate scripts;
    higher values can help on faster disks but may overload smaller machines.
    """
    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        return list(executor.map(load_image_fn, paths))



# ============================================================================
# Functions lifted from canonical generate scripts (Phase J)
# Each is byte-for-byte from its source; hashes recorded for verification.
# ============================================================================

# Lifted from scripts/legacy/generate_food101.py (hash: aa8470fa, 17 lines)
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


# Lifted from scripts/legacy/generate_food101.py (hash: 5a520508, 157 lines)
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


# Lifted from scripts/legacy/generate_pathmnist.py (hash: 824ff259, 141 lines)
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

