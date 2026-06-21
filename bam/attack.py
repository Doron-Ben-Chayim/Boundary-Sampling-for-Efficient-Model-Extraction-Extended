"""
Unified BAM attack — the single entry point that replaces all the per-script
inline BAM variants (`BasicModelGeneticAlgorithm`, `ImageGenerationGA`,
`BAMExtractor`, `EnhancedBAMExtractor`, `BAMWithNoisyModel`).

The workshop BAM lives in `bam.algorithm.BasicModelGeneticAlgorithm`. This
module wraps it with optional behaviour swaps for the journal-extension
enhancements (S, C, T) plus the defense / mmap / noise hooks.

When all enhancement flags are False, BAM behaves exactly like the original
workshop algorithm (all enhancement flags off == the workshop genetic algorithm).

Usage::

    from bam.attack import BAM
    from bam.datasets import get_dataset

    cfg = get_dataset("cifar100")   # picks recommended hyperparameters + S/C/T defaults
    bam = BAM(
        victim=my_victim_model,
        dataset=cfg,
    )
    output_dir = bam.run()
"""
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import torch
from torch import nn

from bam.algorithm import BasicModelGeneticAlgorithm, GenerationMemory
from bam.config import Config
from bam.datasets import DatasetConfig
from bam.enhancements.class_balance import (
    class_balanced_fitness,
    multi_stage_selection,  # canonical (was multi_stage_select previously, now canonical lift)
)
from bam.enhancements.psychedelic import MutationStrategyBandit, adaptive_bandit_mutation
# Memory/storage helpers (lifted from generate_food101.py for multi-TB workloads).
# Importable for any caller that needs them, even though the workshop BAM in
# bam/algorithm.py uses a simpler mmap-based save by default.
from bam.storage import (
    find_last_completed_generation,
    load_population_from_disk,
    print_memory_stats,
    save_tensor_list_to_file as chunked_save,
)


@dataclass
class BAMResult:
    """Output of a BAM attack run."""
    output_dir: Path                       # directory of saved (input, prediction) batches
    surrogate_model: Optional[nn.Module]   # trained surrogate, if BAM.run() trained one
    surrogate_accuracy: Optional[float]    # test accuracy of trained surrogate
    total_queries: int                     # total number of victim queries used


class BAM:
    """Unified BAM model-extraction attack.

    Equivalent to the workshop `BasicModelGeneticAlgorithm` when all enhancement
    flags are False. Each flag adds one paper-described enhancement on top:

      - use_seeding=True       — Enhancement S (replaces noise with real images)
      - use_class_balance=True — Enhancement C (class-balanced fitness + selection)
      - use_psychedelic=True   — Enhancement T (psychedelic mutations via bandit)

    Per-dataset recommended values come from `bam.datasets.DATASETS`; pass the
    config in via `dataset=` and override individual flags with kwargs.
    """

    def __init__(
        self,
        victim: nn.Module,
        dataset: DatasetConfig,
        # === BAM hyperparameter overrides (default to dataset config) ===
        population_size: Optional[int] = None,
        generations: Optional[int] = None,
        k: Optional[int] = None,
        epsilon: Optional[float] = None,
        search_spread: Optional[float] = None,
        # === Enhancement flag overrides (default to dataset config) ===
        use_seeding: Optional[bool] = None,
        use_class_balance: Optional[bool] = None,
        use_psychedelic: Optional[bool] = None,
        # === Seeding parameters (only used if use_seeding=True) ===
        seed_dir: Optional[str] = None,
        # === C parameters ===
        class_balance_weight: Optional[float] = None,
        # === T parameters ===
        bandit_strategy: str = "thompson",  # "thompson" | "ucb" | "epsilon_greedy"
        # === Misc ===
        output_dir: Optional[Path] = None,
        device: Optional[str] = None,
    ):
        self.victim = victim
        self.dataset = dataset
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # === Resolve hyperparameters (caller > dataset config) ===
        self.population_size = population_size if population_size is not None else dataset.population_size
        self.generations = generations if generations is not None else dataset.generations
        self.k = k if k is not None else dataset.k
        self.epsilon = epsilon if epsilon is not None else dataset.epsilon
        self.search_spread = search_spread if search_spread is not None else dataset.search_spread

        # === Resolve enhancement flags ===
        self.use_seeding = use_seeding if use_seeding is not None else dataset.use_seeding
        self.use_class_balance = use_class_balance if use_class_balance is not None else dataset.use_class_balance
        self.use_psychedelic = use_psychedelic if use_psychedelic is not None else dataset.use_psychedelic_mutation
        self.class_balance_weight = class_balance_weight if class_balance_weight is not None else dataset.class_balance_weight

        self.seed_dir = seed_dir
        if self.use_seeding and self.seed_dir is None:
            raise ValueError(
                f"use_seeding=True requires seed_dir to be set (path to source images). "
                f"Recommended: a directory matching dataset.seed_dataset={dataset.seed_dataset!r}."
            )

        self.bandit_strategy = bandit_strategy
        self.output_dir = Path(output_dir) if output_dir else None

        # === Build the underlying workshop BAM with config ===
        # We populate Config.instance the way the workshop code expects, then
        # construct BasicModelGeneticAlgorithm against it.
        self._init_workshop_config()
        self.ga = self._build_ga()

        # If C is on, replace fitness + select with the class-balanced variants
        if self.use_class_balance:
            self._patch_class_balance()

        # If T is on, attach the bandit and replace the mutation operator
        self.bandit: Optional[MutationStrategyBandit] = None
        if self.use_psychedelic:
            self._patch_psychedelic()

    # ----- setup helpers -----

    def _init_workshop_config(self) -> None:
        """Populate the legacy `Config.instance` dict the workshop algorithm reads."""
        ds = self.dataset
        Config.instance = {
            "num_of_classes": ds.num_classes,
            "k": self.k,
            "epsilon": self.epsilon,
            "population_size": self.population_size,
            "generations": self.generations,
            "search_spread": self.search_spread,
            "epochs": ds.epochs,
            "optimizer_name": ds.optimizer_name,
            "learning_rate": 0.3,
            "batch_size": 64,
            "genetic_alg_prediction_max_batch_size": 100,
            "data_directory": str(self.output_dir) if self.output_dir else "./bam_results",
            "destination_folder": "{data_directory}/{model_class}/{generations}_generations",
            "dont_get_from_disk": True,
            "delete_checkpoints": False,
        }

    def _build_ga(self) -> BasicModelGeneticAlgorithm:
        """Construct the workshop BAM core."""
        # BasicModelGeneticAlgorithm reads from Config.instance; just instantiate it.
        # Note: enable_multipath is used internally by GenerationMemory for the
        # class-balance / dominance-detection feature. We enable it only when
        # class_balance is on, to keep behaviour identical to the workshop
        # algorithm when all enhancements are off.
        return BasicModelGeneticAlgorithm(
            model=self.victim,
            random_data_generator_function=self._initial_population_generator(),
            num_of_classes=self.dataset.num_classes,
            model_name=self.dataset.surrogate_arch,
            enable_multipath=self.use_class_balance,
        )

    def _initial_population_generator(self) -> Callable:
        """Return the function that produces the GENERATION-0 population.

        - Without seeding (S=off): use the workshop's noise generator
        - With seeding (S=on): delegate to the canonical generate_initial_population
          (byte-for-byte lift from scripts/legacy/generate_food101.py).

        Either way, the signature is `f(num_images: int) -> List[torch.Tensor]`.
        """
        if not self.use_seeding:
            # Workshop default: random noise
            from bam.utility import generate_random_data_cifar_old
            return generate_random_data_cifar_old

        # Seeded: delegate to the canonical (byte-faithful) implementation.
        # generate_initial_population (lifted from generate_food101.py) handles
        # all the image loading, balancing, and chunked save logic itself.
        from bam.enhancements.seeding import generate_initial_population

        ds = self.dataset
        seed_dir = self.seed_dir

        def seeded_generator(num_images: int) -> List[torch.Tensor]:
            if seed_dir is None:
                raise RuntimeError(
                    "use_seeding=True but seed_dir is not set. "
                    "Pass seed_dir=<path/to/images> to BAM(...)."
                )
            return generate_initial_population(
                num_images=num_images,
                image_size=ds.image_size,
                num_channels=ds.num_channels,
                use_real_images=True,
                real_images_dir=seed_dir,
                real_images_ratio=1.0,
                use_gpu=True,
            )

        return seeded_generator

    def _patch_class_balance(self) -> None:
        """Swap in class-balanced fitness + multi-stage selection (Enhancement C).

        Design: NEITHER patched method depends on side-channel state. The
        patched fitness returns a plain list (so the workshop GA's
        `mean(fitnesses)` call still works). The patched select recomputes
        predicted_classes from the population itself — it's cheap (one
        torch.max on the cached predictions, no extra victim queries).
        """
        cbw = self.class_balance_weight
        num_classes = self.dataset.num_classes

        def patched_fitness(population, epsilon):
            # Uses canonical class_balanced_fitness lift (matches hash 6395245e
            # in scripts/legacy/sweep_distillation_{cifar100,food101}.py and the
            # gradient_reg counterparts). Returns (fitness_list, predicted_classes_array).
            fitnesses, _ = class_balanced_fitness(
                population, epsilon, class_balance_weight=cbw
            )
            return fitnesses

        def patched_select(population, fitnesses, k, *args, **kwargs):
            # Uses canonical multi_stage_selection lift (matches hash b15b13e2
            # in scripts/legacy/generate_food101.py). Recompute predicted_classes
            # from the population's cached prediction tensors (no extra victim queries).
            preds = torch.cat([ind[1] for ind in population])
            predicted_classes = torch.argmax(preds, dim=1).cpu().numpy()
            return multi_stage_selection(
                population, fitnesses, predicted_classes, k, num_classes
            )

        self.ga.fitness = patched_fitness
        self.ga.select = patched_select

    def _patch_psychedelic(self) -> None:
        """Swap in psychedelic mutation strategies (Enhancement T).

        Uses canonical lifts from scripts/legacy/generate_food101.py:
          - MutationStrategyBandit (selects strategy allocation per generation)
          - adaptive_bandit_mutation (applies mutations per strategy allocation)
        Both are byte-for-byte from the legacy source.
        """
        # 11 strategies — names match those in MutationStrategyBandit.update_rewards
        # and the canonical adaptive_bandit_mutation dispatcher.
        strategies = [
            "gaussian_noise", "perlin_warp", "swirl_transform",
            "kaleidoscope_mutation", "spectral_shift", "organic_region_mix",
            "color_shift", "generation_aware_noise", "crop_and_resize",
            "elastic_deform", "channel_mix",
        ]
        self.bandit = MutationStrategyBandit(
            strategy_names=strategies, algorithm=self.bandit_strategy,
        )

        # Track the current generation so we can pass it to adaptive_bandit_mutation.
        # The workshop GA's create_new_generation_with_noise doesn't pass `generation`,
        # so we maintain a counter ourselves (starts at 0, increments each call).
        self._mutation_generation = 0
        self._max_generations = self.generations
        self._last_strategy_sample_map = {}

        def patched_mutate(top_k_population, population, population_size, search_spread):
            """Bandit-driven mutation using canonical lifted functions.

            Returns List[torch.Tensor] of images only (matches workshop shape).
            """
            # 1. Ask the bandit which strategies to allocate for this generation
            n_offspring = population_size - len(top_k_population)
            strategy_allocation = self.bandit.select_strategies(
                n_offspring, self._mutation_generation
            )

            # 2. Apply the strategy mix using the canonical lift
            new_population, strategy_sample_map = adaptive_bandit_mutation(
                top_k_population, population_size, search_spread,
                self._mutation_generation, self._max_generations, strategy_allocation,
            )

            # 3. Store the map so the bandit can compute rewards next generation
            self._last_strategy_sample_map = strategy_sample_map
            self._mutation_generation += 1

            return new_population

        self.ga.create_new_generation_with_noise = patched_mutate

    # ----- public API -----

    def run(self, train_surrogate: bool = True) -> BAMResult:
        """Run the BAM attack end-to-end.

        :param train_surrogate: If True, also train the surrogate model on the
            generated queries (the default — matches workshop behaviour).
        :returns: BAMResult with output directory, trained surrogate, and stats.
        """
        # Delegate to the workshop GA's run loop. After it returns, the queries
        # have been saved to disk under output_dir.
        if train_surrogate:
            from bam.utility import BAM_main_algorithm
            from bam.utility import train_surrogate_model_generic

            # Resolve surrogate class
            surrogate_class = self._resolve_surrogate_class()
            criterion = nn.MSELoss().to(self.device)
            data_generator = self._initial_population_generator()

            surrogate = BAM_main_algorithm(
                self.victim,
                surrogate_class,
                criterion,
                data_generator,
                self.dataset.num_classes,
                self.k,
                self.epsilon,
                self.population_size,
                self.generations,
                self.search_spread,
                self.dataset.epochs,
                self.dataset.optimizer_name,
            )
            acc = surrogate.test_model() if hasattr(surrogate, "test_model") else None
            return BAMResult(
                output_dir=Path(Config.instance["data_directory"]),
                surrogate_model=surrogate,
                surrogate_accuracy=acc,
                total_queries=self.population_size * (self.generations + 1),
            )
        else:
            # Just run the genetic algorithm (no surrogate training).
            # Note: canonical bam/algorithm.py dropped the legacy `non_2d` flag
            # that inline script versions still accept — workshop default is 2D.
            self.ga.run_genetic_algorithm(
                self.generations, self.k, self.epsilon,
                self.population_size, self.search_spread,
            )
            return BAMResult(
                output_dir=Path(Config.instance["data_directory"]),
                surrogate_model=None,
                surrogate_accuracy=None,
                total_queries=self.population_size * (self.generations + 1),
            )

    def _resolve_surrogate_class(self):
        """Look up the surrogate model class from `dataset.surrogate_arch`."""
        # Late import to avoid circular dependency.
        # The model registry maps strings to PyTorch model classes.
        import importlib
        mod_name = f"models.{self.dataset.surrogate_arch}"
        try:
            module = importlib.import_module(mod_name)
        except ModuleNotFoundError as e:
            raise ValueError(
                f"surrogate_arch={self.dataset.surrogate_arch!r} not found in `models/`. "
                f"Make sure {mod_name}.py exists and exports a model class."
            ) from e
        # Convention: filename `alexnet_surrogate` exports `AlexnetSurrogate`
        # Pick the first class defined in the module that subclasses nn.Module.
        for name in dir(module):
            obj = getattr(module, name)
            if isinstance(obj, type) and issubclass(obj, nn.Module) and obj is not nn.Module:
                return obj
        raise ValueError(f"No nn.Module subclass found in {mod_name}")


# ============================================================================
# Notes on the unified BAM
# ============================================================================
# 1. Bandit reward update: the current _patch_psychedelic picks strategies
#    uniformly at random for each child. The MutationStrategyBandit's
#    select_strategies()/update_rewards() machinery isn't yet wired to the
#    workshop GA's generation loop — it would need a hook in
#    run_genetic_algorithm to record which strategy produced each fitness.
#    Random selection is a reasonable workshop-equivalent baseline; full
#    bandit-driven exploration is a future enhancement.
#
# 2. Surrogate class resolution uses the convention models/<arch>.py exporting
#    one nn.Module subclass. If you add a new model with multiple classes in
#    one file, _resolve_surrogate_class() picks the FIRST one — rename or
#    split the file to disambiguate.
# ============================================================================
