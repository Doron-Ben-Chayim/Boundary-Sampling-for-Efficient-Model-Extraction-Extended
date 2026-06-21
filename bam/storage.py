"""
Chunked storage helpers for BAM-generated query data.

These functions handle the multi-TB-scale storage layer that the journal-extension
scalability runs need (Table 9 — Food-101 at 512x512, Oxford Pets at 224x224, etc.).
Without them, a single large generation can produce a single 20+GB .npy file that
exhausts inodes / file size limits / RAM during writes.

Behaviour summary:
  - save_tensor_list_to_file: splits a large tensor list into _chunk0, _chunk1, ...
                              .npy files of CHUNK_SIZE samples each. Optionally
                              gzip-compresses output.
  - load_population_from_disk: reads the chunks back, reconstructing the tensor list.
                               Supports both chunked and single-file layouts (legacy).
  - print_memory_stats: per-generation RAM/VRAM logging for long-running jobs.

Source: extracted byte-for-byte from scripts/legacy/generate_food101.py
(the canonical "large-resolution" version which handles up to 512x512 inputs
across 100 generations).

These helpers REPLACE the simpler memory-mapped save in bam/algorithm.py for
multi-TB workloads. For smaller workloads (CIFAR-10 size), the algorithm.py
mmap version is fine. The unified bam.attack.BAM picks the right one based on
the dataset's image_size.
"""
import gc
import gzip
import logging
import os
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch


logger = logging.getLogger(__name__)


import glob as glob_module
import psutil
import shutil
import traceback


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


# ============================================================================
# Checkpoint resume (lifted from generate_food101.py::_find_last_completed_generation)
# ============================================================================

def find_last_completed_generation(directory, generations, save_mode='full'):
    """Find the last generation that was fully saved to disk.

    Returns a tuple: (last_complete_gen, original_gen_target) where:
      - last_complete_gen: generation number of the last complete generation, or -1 if none found
      - original_gen_target: the original generations target used when files were saved

    Allows resumption even when the target number of generations has changed.
    Use this to skip already-completed generations on a restarted multi-day run.

    Source: scripts/legacy/generate_food101.py::ImageGenerationGA._find_last_completed_generation
    Lifted as a free function (no longer needs `self`).
    """
    import glob as glob_module
    import re

    # Discover what generation targets exist in the directory
    if save_mode in ['minimal', 'compressed']:
        all_files = glob_module.glob(f"{directory}/Toward_proxy_dataset_confidence_*_batch_*_chunk*_input.npy.gz")
        if not all_files:
            all_files = glob_module.glob(f"{directory}/Toward_proxy_dataset_confidence_*_batch_*_input.npy.gz")
    else:
        all_files = glob_module.glob(f"{directory}/Toward_proxy_dataset_confidence_*_batch_*_chunk*_input.npy")
        if not all_files:
            all_files = glob_module.glob(f"{directory}/Toward_proxy_dataset_confidence_*_batch_*_input.npy")

    if not all_files:
        return -1, generations

    pattern = re.compile(r'Toward_proxy_dataset_confidence_(\d+)_batch_(\d+)')
    gen_targets = set()
    batches_by_target = {}

    for f in all_files:
        match = pattern.search(f)
        if match:
            gen_target = int(match.group(1))
            batch_num = int(match.group(2))
            gen_targets.add(gen_target)
            batches_by_target.setdefault(gen_target, set()).add(batch_num)

    if not gen_targets:
        return -1, generations

    # Pick the generation target with the longest contiguous batch run from 0
    best_target = None
    best_max_batch = -1
    for target in sorted(gen_targets, reverse=True):
        batches = batches_by_target.get(target, set())
        if not batches:
            continue
        max_batch = max(batches)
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

    logger.info(f"Found existing files with generation target {best_target}, batches 0-{best_max_batch}")
    return best_max_batch, best_target
