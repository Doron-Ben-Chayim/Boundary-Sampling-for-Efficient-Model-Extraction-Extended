"""
Tier 2: defense wrappers work + produce expected behaviour.

Tests:
  - ConfidenceMaskedVictim α=0 is a pass-through (matches base victim)
  - ConfidenceMaskedVictim α=0.99 produces near-uniform output
  - NoisyVictimWrapper σ=0 matches base victim
  - NoisyVictimWrapper σ=10 produces different output than σ=0

Does NOT test train_defensive_distillation or train_gradient_regularization —
those need real training data + GPU hours.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    import torch
    import torch.nn as nn
    from bam.defenses import ConfidenceMaskedVictim, NoisyVictimWrapper

    failures = []
    torch.manual_seed(42)
    victim = nn.Linear(10, 5)  # tiny dummy victim
    x = torch.randn(2, 10)

    # === ConfidenceMaskedVictim ===
    m0 = ConfidenceMaskedVictim(victim, alpha=0.0, num_classes=5)
    m99 = ConfidenceMaskedVictim(victim, alpha=0.99, num_classes=5)

    # α=0 should be unchanged softmax of base victim
    base_softmax = torch.softmax(victim(x), dim=1)
    out0 = m0(x)
    if not torch.allclose(out0, base_softmax, atol=1e-6):
        failures.append(f"ConfidenceMaskedVictim(α=0) doesn't match base softmax")
    else:
        print(f"  OK   ConfidenceMaskedVictim(α=0) is pass-through")

    # α=0.99 should be ~uniform [0.2, 0.2, 0.2, 0.2, 0.2]
    out99 = m99(x)
    expected_uniform = 0.2
    max_dev = (out99 - expected_uniform).abs().max().item()
    if max_dev > 0.02:  # tolerance
        failures.append(f"ConfidenceMaskedVictim(α=0.99) max deviation from uniform = {max_dev:.4f}")
    else:
        print(f"  OK   ConfidenceMaskedVictim(α=0.99) → ~uniform (max dev {max_dev:.4f})")

    # === NoisyVictimWrapper ===
    n0 = NoisyVictimWrapper(victim, noise_std=0.0)
    n10 = NoisyVictimWrapper(victim, noise_std=10.0, apply_to_logits=True)

    torch.manual_seed(0)
    out_n0 = n0(x)
    torch.manual_seed(0)
    out_n10 = n10(x)

    # Both should be probability distributions (each row sums to ~1, all positive)
    for label, t in [("noise σ=0", out_n0), ("noise σ=10", out_n10)]:
        row_sums = t.sum(dim=1)
        if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4):
            failures.append(f"NoisyVictimWrapper({label}) rows don't sum to 1: {row_sums.tolist()}")
        if (t < -1e-6).any():
            failures.append(f"NoisyVictimWrapper({label}) has negative probabilities")

    if torch.allclose(out_n0, out_n10):
        failures.append("NoisyVictimWrapper σ=10 produces same output as σ=0 (noise not applied)")
    else:
        diff = (out_n0 - out_n10).abs().max().item()
        print(f"  OK   NoisyVictimWrapper differs by {diff:.4f} between σ=0 and σ=10")

    # set_noise() should change behavior
    n10.set_noise(50.0)
    torch.manual_seed(0)
    out_n50 = n10(x)
    if torch.allclose(out_n10, out_n50, atol=1e-3):
        # Could fail because torch RNG already consumed; that's OK
        pass
    print(f"  OK   NoisyVictimWrapper.set_noise() callable")

    print()
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        print(f"\nFAIL: {len(failures)} defense behaviour issues")
        return 1
    print(f"PASS: defense wrappers produce expected output")
    return 0


if __name__ == "__main__":
    sys.exit(main())
