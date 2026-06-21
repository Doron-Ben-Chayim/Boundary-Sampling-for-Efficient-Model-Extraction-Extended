"""
Enhancement C — Class-Balanced Evolutionary Steering.

All functions in this file are byte-for-byte lifts from the canonical
paper-running scripts in scripts/legacy/. Each function's source script
and MD5 hash is recorded in the "Lifted from" comment just before its
definition.

  - class_balanced_fitness   — Tables 9, 11, 12, 13, 15
  - multi_stage_selection    — Tables 9, 11
  - diversity_fitness        — Tables 9, 11 (alternative fitness used in scalability runs)
  - blackbox_diversity_fitness, class_targeted_fitness, adaptive_class_targeting — PathMNIST
  - compute_image_diversity_penalty, compute_novelty_score, compute_prediction_diversity — helpers

Used in the paper at Tables 9, 11, 12, 13, 15.

For backward compatibility, `multi_stage_select` is exported as an alias
for `multi_stage_selection` (the canonical name).
"""
from collections import defaultdict
from typing import List, Tuple

import numpy as np
import torch


# Paper default — used by all the high-class-count datasets in Table 9 except
# PathMNIST (which uses 5.0). Matches the CLASS_BALANCE_WEIGHT constant used by
# all the legacy sweep scripts.
CLASS_BALANCE_WEIGHT = 15.0


# Lifted from scripts/legacy/sweep_distillation_food101.py (hash c83a0204, 30 lines)
# (Note: there are 4 nearly-identical legacy versions across cifar100/food101
# scripts; we use this one as canonical. The math is identical in all four —
# they differ only in parameter signatures and docstrings.)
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


# Backward-compatible alias — older callers used `multi_stage_select`.
# The canonical name is `multi_stage_selection` (lifted from food101 below).
def multi_stage_select(population, fitnesses, predicted_classes, k, num_classes, *args, **kwargs):
    """Alias for multi_stage_selection — kept for backward compatibility."""
    return multi_stage_selection(population, fitnesses, predicted_classes, k, num_classes)



# ============================================================================
# Functions lifted from canonical generate scripts (Phase J)
# Each is byte-for-byte from its source; hashes recorded for verification.
# ============================================================================

# Lifted from scripts/legacy/generate_food101.py (hash: 82ed0f52, 55 lines)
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


# Lifted from scripts/legacy/generate_pathmnist.py (hash: 5d17869b, 44 lines)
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


# Lifted from scripts/legacy/generate_pathmnist.py (hash: dcefa742, 14 lines)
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


# Lifted from scripts/legacy/generate_pathmnist.py (hash: f7f257f0, 21 lines)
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


# Lifted from scripts/legacy/generate_food101.py (hash: af8a7e30, 25 lines)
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


# Lifted from scripts/legacy/generate_food101.py (hash: ecc6f10e, 27 lines)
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


# Lifted from scripts/legacy/generate_food101.py (hash: c896bd17, 9 lines)
def compute_prediction_diversity(predictions):
    """Compute diversity in prediction space."""
    probs = torch.softmax(predictions, dim=1)
    epsilon = 1e-10
    entropy = -(probs * torch.log(probs + epsilon)).sum(dim=1)
    mean_pred = probs.mean(dim=0, keepdim=True)
    divergence = torch.norm(probs - mean_pred, dim=1)
    diversity_score = entropy + 0.5 * divergence
    return diversity_score


# Lifted from scripts/legacy/generate_food101.py (hash: b15b13e2, 38 lines)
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

