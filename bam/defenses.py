"""
Defense implementations from the journal-extension paper (Tables 12, 13, Figure 9).

Four passive defenses, each tested in the paper and shown to NOT actually
defend against BAM:

  1. Defensive distillation (Table 12, Papernot 2016)
  2. Gradient regularization (Table 12, Ross & Doshi-Velez 2018)
  3. Confidence masking / post-hoc smoothing (Table 13)
  4. Output noise injection (Figure 9)

The first two MODIFY the victim during training. The last two WRAP an
already-trained victim so it perturbs its outputs at query time.

All four are extracted byte-for-byte from the corresponding scripts:
  - train_defensive_distillation: scripts/sweep_distillation_cifar10.py:671
  - train_gradient_regularization: scripts/sweep_gradient_reg_cifar10.py:671
  - ConfidenceMaskedVictim:        scripts/sweep_smoothing_posthoc.py:1385 (_apply_smoothing)
  - NoisyVictimWrapper:            scripts/noise_defense_integration.py:40
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim


# ============================================================================
# Defense 1 — Defensive distillation (Table 12)
# ============================================================================

def train_defensive_distillation(
    student: nn.Module,
    teacher: nn.Module,
    trainloader,
    temperature: float,
    epochs: int = 50,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Train `student` to mimic `teacher` at temperature `T` (Papernot 2016).

    The teacher must already be trained. The student learns from softened
    teacher logits via KL divergence at temperature T. Returns the trained
    student model.

    Source: scripts/sweep_distillation_cifar10.py::train_defensive_distillation,
    lines 671-713. The original function trains the teacher inline; here we
    accept a pre-trained teacher to decouple the two concerns (caller can
    reuse one teacher across multiple T values).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    student.to(device)
    teacher.to(device)
    teacher.eval()

    optimizer = optim.AdamW(student.parameters(), lr=lr)

    for epoch in range(epochs):
        student.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                teacher_logits = teacher(images)
                soft_labels = F.softmax(teacher_logits / temperature, dim=1)
            student_logits = student(images)
            student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
            # The standard distillation loss scales by T^2 to keep gradient
            # magnitudes comparable across temperatures.
            loss = F.kl_div(student_log_probs, soft_labels, reduction='batchmean') * (temperature ** 2)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(student_logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        if (epoch + 1) % 10 == 0:
            print(f"  Student epoch [{epoch+1}/{epochs}] "
                  f"Loss: {running_loss/len(trainloader):.4f} "
                  f"Acc: {100*correct/total:.2f}%")

    return student


# ============================================================================
# Defense 2 — Gradient regularization (Table 12)
# ============================================================================

def train_gradient_regularization(
    model: nn.Module,
    trainloader,
    grad_lambda: float,
    epochs: int = 50,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Train `model` with input-gradient regularization (Ross & Doshi-Velez 2018).

    Adds `grad_lambda * mean(input_grad^2)` to the standard cross-entropy loss,
    forcing the model to have small input gradients. Defeats gradient-based
    attacks; useless against BAM which is gradient-free.

    Source: scripts/sweep_gradient_reg_cifar10.py::train_gradient_regularization,
    lines 671-695. Lifted byte-for-byte.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            images.requires_grad_(True)
            optimizer.zero_grad()
            outputs = model(images)
            ce_loss = criterion(outputs, labels)
            input_grad = torch.autograd.grad(
                ce_loss, images, create_graph=True, retain_graph=True
            )[0]
            grad_penalty = torch.mean(input_grad ** 2)
            loss = ce_loss + grad_lambda * grad_penalty
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch [{epoch+1}/{epochs}] "
                  f"Loss: {running_loss/len(trainloader):.4f} "
                  f"Acc: {100*correct/total:.2f}%")

    return model


# ============================================================================
# Defense 3 — Confidence masking / post-hoc smoothing (Table 13)
# ============================================================================

class ConfidenceMaskedVictim(nn.Module):
    """Wrap a trained victim so its softmax outputs are blended with a uniform.

      p' = (1 - alpha) * softmax(z) + alpha / C

    The victim's WEIGHTS are unchanged. Only the API response is smoothed.
    With alpha=0 this is a pass-through; with alpha=1 the output is uniform
    (no information).

    Source: scripts/sweep_smoothing_posthoc.py::_apply_smoothing (lines 1385-1390).
    Original was a method on EnhancedBAMExtractor; here it's a victim wrapper
    so it composes with any attacker, not just BAM.
    """
    def __init__(self, victim: nn.Module, alpha: float, num_classes: int):
        super().__init__()
        self.victim = victim
        self.alpha = alpha
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.victim(x)
        probs = F.softmax(logits, dim=1)
        if self.alpha == 0.0:
            return probs
        uniform = torch.ones_like(probs) / self.num_classes
        return (1 - self.alpha) * probs + self.alpha * uniform

    # Delegate test_model() to the underlying victim — most BAM scripts call
    # this on the victim, but the SMOOTHED victim should report the same
    # clean-task accuracy as the underlying model (smoothing doesn't change
    # argmax).
    def test_model(self):
        if hasattr(self.victim, "test_model"):
            return self.victim.test_model()
        raise AttributeError("Underlying victim has no test_model() method")


# ============================================================================
# Defense 4 — Output noise injection (Figure 9)
# ============================================================================

class NoisyVictimWrapper(nn.Module):
    """
    Wraps a victim model to inject noise into predictions.
    Simulates API-level defense mechanism.
    
    This is the KEY modification to evaluate noise defenses.
    """
    
    def __init__(
        self,
        model: nn.Module,
        noise_std: float = 0.0,
        apply_to_logits: bool = False,
        renormalize: bool = True
    ):
        """
        Args:
            model: Original victim model
            noise_std: Standard deviation of Gaussian noise
            apply_to_logits: If True, add noise to logits; if False, to probabilities
            renormalize: If True, renormalize probabilities after adding noise
        """
        super().__init__()
        self.model = model
        self.noise_std = noise_std
        self.apply_to_logits = apply_to_logits
        self.renormalize = renormalize
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get clean model output
        logits = self.model(x)
        
        if self.noise_std == 0:
            return F.softmax(logits, dim=1)
        
        if self.apply_to_logits:
            # Add noise to logits (before softmax)
            noisy_logits = logits + torch.randn_like(logits) * self.noise_std
            return F.softmax(noisy_logits, dim=1)
        else:
            # Add noise to probabilities (after softmax)
            probs = F.softmax(logits, dim=1)
            noisy_probs = probs + torch.randn_like(probs) * self.noise_std
            
            if self.renormalize:
                # Clip and renormalize
                noisy_probs = torch.clamp(noisy_probs, min=1e-8)
                noisy_probs = noisy_probs / noisy_probs.sum(dim=1, keepdim=True)
            
            return noisy_probs
    
    def set_noise(self, noise_std: float):
        """Update noise level dynamically."""
        self.noise_std = noise_std