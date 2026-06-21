"""Journal-extension enhancements to BAM (Tables 9, 11 in the paper).

  S - image seeding             (seeding.py)
  C - class-balanced steering   (class_balance.py)
  T - psychedelic mutations + multi-armed bandit (psychedelic.py)

Each enhancement is independently togglable via flags in `bam.attack.BAM`.
Per-dataset recommendations are encoded in `bam.datasets.DATASETS`.

All exported symbols here are byte-faithful lifts from
scripts/legacy/generate_food101.py (and a few pathmnist-specific helpers from
scripts/legacy/generate_pathmnist.py). Source hashes are recorded in the
"Lifted from" comments inside each module.
"""
# Class-balance machinery (Enhancement C)
from bam.enhancements.class_balance import (
    class_balanced_fitness,
    multi_stage_selection,
    diversity_fitness,
    blackbox_diversity_fitness,
    class_targeted_fitness,
    adaptive_class_targeting,
    compute_image_diversity_penalty,
    compute_novelty_score,
    compute_prediction_diversity,
    # Backward-compat alias for callers of the older name:
    multi_stage_select,
)

# Psychedelic mutations (Enhancement T)
from bam.enhancements.psychedelic import (
    MutationStrategyBandit,
    adaptive_bandit_mutation,
    improved_mutation,
    # Individual operators (all lifted from generate_food101.py):
    perlin_warp, swirl_transform, organic_region_mix, kaleidoscope_mutation,
    spectral_shift, psychedelic_color_shift, smooth_noise_mutation,
    geometric_mutation, photometric_jitter, gradient_blend,
)

# Image seeding (Enhancement S)
from bam.enhancements.seeding import generate_initial_population

# Image-space helpers used by the above
from bam.enhancements._image_ops import (
    normalize_for_model, denormalize_from_model,
    generate_fourier_noise, bilinear_sample,
)

__all__ = [
    # C
    "class_balanced_fitness", "multi_stage_selection", "multi_stage_select",
    "diversity_fitness", "blackbox_diversity_fitness", "class_targeted_fitness",
    "adaptive_class_targeting",
    "compute_image_diversity_penalty", "compute_novelty_score", "compute_prediction_diversity",
    # T
    "MutationStrategyBandit", "adaptive_bandit_mutation", "improved_mutation",
    "perlin_warp", "swirl_transform", "organic_region_mix", "kaleidoscope_mutation",
    "spectral_shift", "psychedelic_color_shift", "smooth_noise_mutation",
    "geometric_mutation", "photometric_jitter", "gradient_blend",
    # S
    "generate_initial_population",
    # helpers
    "normalize_for_model", "denormalize_from_model",
    "generate_fourier_noise", "bilinear_sample",
]
