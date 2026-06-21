"""
Tiny standalone proof-of-concept: can the unified bam.attack.BAM class
actually run a single generation of BAM on CIFAR-10 without crashing?

This is NOT a real attack — the victim is random-weights, the surrogate
isn't trained, and we only run 1 generation with a tiny population.
The goal is just to exercise the unified library's wiring.

Run from repo root:
    python _proof_of_concept.py
"""
import sys
import traceback

print("=" * 70)
print("BAM unified library — proof of concept")
print("=" * 70)

# Step 1: imports
print("\n[1/5] Importing bam.attack.BAM...")
try:
    from bam.attack import BAM
    from bam.datasets import get_dataset
    print("      OK")
except Exception as e:
    print(f"      FAIL: {e}")
    traceback.print_exc()
    sys.exit(1)

# Step 2: get the cifar10 config (workshop baseline — no enhancements)
print("\n[2/5] Loading cifar10 dataset config...")
try:
    cfg = get_dataset("cifar10")
    print(f"      OK — {cfg.name}: {cfg.num_classes} classes, "
          f"{cfg.image_size}x{cfg.image_size}, "
          f"S={cfg.use_seeding} C={cfg.use_class_balance} T={cfg.use_psychedelic_mutation}")
except Exception as e:
    print(f"      FAIL: {e}")
    traceback.print_exc()
    sys.exit(1)

# Step 3: build a fake victim (random-weight Alexnet)
print("\n[3/5] Building a random-weight Alexnet victim...")
try:
    import torch
    from models.alexnet import Alexnet
    # Note: Alexnet's constructor takes (name, n_outputs). It probably also
    # requires a trainloader/testloader. Let's see what blows up.
    victim = Alexnet("poc_victim", cfg.num_classes)
    print(f"      OK — Alexnet built ({sum(p.numel() for p in victim.parameters())} params)")
except Exception as e:
    print(f"      FAIL: {e}")
    traceback.print_exc()
    sys.exit(1)

# Step 4: construct the BAM attacker with TINY hyperparameters
print("\n[4/5] Constructing BAM with tiny hyperparameters...")
try:
    bam = BAM(
        victim=victim,
        dataset=cfg,
        # Override to tiny values so this finishes in seconds, not hours
        population_size=20,
        generations=1,
        k=5,
    )
    print(f"      OK — BAM constructed")
    print(f"      ga={type(bam.ga).__name__}, "
          f"S={bam.use_seeding}, C={bam.use_class_balance}, T={bam.use_psychedelic}")
except Exception as e:
    print(f"      FAIL: {e}")
    traceback.print_exc()
    sys.exit(1)

# Step 5: try to actually run 1 generation
print("\n[5/5] Running 1 generation of BAM (this is where it'll likely break)...")
try:
    result = bam.run(train_surrogate=False)
    print(f"      OK — Total queries: {result.total_queries}")
    print(f"      Output dir: {result.output_dir}")
except Exception as e:
    print(f"      FAIL: {type(e).__name__}: {e}")
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 70)
print("All 5 steps passed. The foundation works.")
print("=" * 70)
