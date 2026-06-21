"""
Integration Script: Noise Defense Evaluation with Existing BAM Code

This script integrates the noise defense evaluation with your existing
BAM_Algorithm.py and related files. It shows how to modify your existing
code to run the reviewer-requested experiments.

Usage:
    1. Place this file in your BAM_Code directory
    2. Modify the paths and model classes as needed
    3. Run: python noise_defense_integration.py
"""

import sys
import os
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import List, Callable, Dict, Any, Tuple
import matplotlib.pyplot as plt

# Add your BAM code directory to path
# sys.path.append('/path/to/your/BAM_Code')

# Import from your existing code
from BAM_Algorithm import BasicModelGeneticAlgorithm, save_tensor_list_to_file
from BAM_Algorithm_Tabular import BasicModelGeneticAlgorithmTabular
from Config import Config
from DatasetLoader import DatasetLoader
from SmallDatasetsDatasetLoader import SmallDatasetDatasetLoader


# =============================================================================
# NOISY MODEL WRAPPER (Key Addition)
# =============================================================================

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


# =============================================================================
# MODIFIED BAM ALGORITHM FOR NOISE EVALUATION
# =============================================================================

class BAMNoiseEvaluator:
    """
    Wrapper around BasicModelGeneticAlgorithm that supports noise evaluation.
    """
    
    def __init__(
        self,
        clean_victim_model: nn.Module,
        random_data_generator: Callable,
        num_classes: int,
        model_name: str
    ):
        self.clean_victim = clean_victim_model
        self.random_data_generator = random_data_generator
        self.num_classes = num_classes
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def run_bam_with_noise(
        self,
        noise_std: float,
        generations: int,
        k: int,
        epsilon: float,
        population_size: int,
        search_spread: float
    ) -> Tuple[List, int]:
        """
        Run BAM attack against a noisy version of the victim model.
        
        Returns:
            population: Extracted data population
            query_count: Number of queries made
        """
        # Wrap victim with noise
        noisy_victim = NoisyVictimWrapper(
            model=self.clean_victim,
            noise_std=noise_std
        )
        
        # Run BAM
        bam = BasicModelGeneticAlgorithm(
            model=noisy_victim,
            random_data_generator_function=self.random_data_generator,
            num_of_classes=self.num_classes,
            model_name=f"{self.model_name}_noise_{noise_std}"
        )
        
        population = bam.run_genetic_algorithm(
            generations=generations,
            k=k,
            epsilon=epsilon,
            population_size=population_size,
            search_spread=search_spread
        )
        
        return population, bam.query_counter


# =============================================================================
# EVALUATION METRICS
# =============================================================================

def compute_clean_accuracy(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> float:
    """Compute classification accuracy on test set."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # Convert to predictions
            if outputs.dim() > 1:
                _, predicted = outputs.max(1)
            else:
                predicted = outputs.round()
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return correct / total


def compute_agreement_rate(
    model1: nn.Module,
    model2: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> float:
    """Compute prediction agreement rate between two models."""
    model1.eval()
    model2.eval()
    
    agreements = 0
    total = 0
    
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(device)
            
            out1 = model1(inputs)
            out2 = model2(inputs)
            
            if isinstance(out1, tuple):
                out1 = out1[0]
            if isinstance(out2, tuple):
                out2 = out2[0]
            
            pred1 = out1.argmax(dim=1)
            pred2 = out2.argmax(dim=1)
            
            agreements += (pred1 == pred2).sum().item()
            total += inputs.size(0)
    
    return agreements / total


def compute_fidelity(
    surrogate: nn.Module,
    victim: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    """
    Compute multiple fidelity metrics between surrogate and victim.
    
    Returns dict with:
        - agreement: Label agreement rate
        - prob_mse: Mean squared error of probability outputs
        - confidence_correlation: Correlation of confidence values
    """
    surrogate.eval()
    victim.eval()
    
    all_victim_probs = []
    all_surrogate_probs = []
    agreements = 0
    total = 0
    
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(device)
            
            victim_out = victim(inputs)
            surrogate_out = surrogate(inputs)
            
            # Get probabilities
            victim_probs = F.softmax(victim_out, dim=1)
            surrogate_probs = F.softmax(surrogate_out, dim=1)
            
            all_victim_probs.append(victim_probs.cpu())
            all_surrogate_probs.append(surrogate_probs.cpu())
            
            # Agreement
            agreements += (victim_out.argmax(1) == surrogate_out.argmax(1)).sum().item()
            total += inputs.size(0)
    
    # Concatenate all probabilities
    victim_probs = torch.cat(all_victim_probs, dim=0).numpy()
    surrogate_probs = torch.cat(all_surrogate_probs, dim=0).numpy()
    
    # Compute metrics
    prob_mse = np.mean((victim_probs - surrogate_probs) ** 2)
    
    # Confidence correlation
    victim_conf = victim_probs.max(axis=1)
    surrogate_conf = surrogate_probs.max(axis=1)
    conf_corr = np.corrcoef(victim_conf, surrogate_conf)[0, 1]
    
    return {
        'agreement': agreements / total,
        'prob_mse': prob_mse,
        'confidence_correlation': conf_corr
    }


# =============================================================================
# MAIN EXPERIMENT RUNNER
# =============================================================================

def run_noise_defense_experiment_full(
    victim_model: nn.Module,
    surrogate_class: type,
    test_loader: DataLoader,
    random_data_generator: Callable,
    num_classes: int,
    noise_levels: List[float],
    bam_config: Dict[str, Any],
    train_surrogate_fn: Callable,
    num_runs: int = 3,
    save_dir: str = "./noise_defense_results"
):
    """
    Run complete noise defense evaluation experiment.
    
    Args:
        victim_model: Pre-trained victim model
        surrogate_class: Class for surrogate model
        test_loader: Test data for evaluation
        random_data_generator: Function to generate random inputs for BAM
        num_classes: Number of classification classes
        noise_levels: List of noise std values to test
        bam_config: Dict with keys: generations, k, epsilon, population_size, search_spread
        train_surrogate_fn: Function(dataloader) -> trained_model
        num_runs: Number of runs per noise level
        save_dir: Directory to save results
    """
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    victim_model = victim_model.to(device)
    victim_model.eval()
    
    # Results storage
    results = {
        'noise_levels': noise_levels,
        'clean_accuracy_mean': [],
        'clean_accuracy_std': [],
        'bam_agreement_mean': [],
        'bam_agreement_std': [],
        'bam_fidelity_mse_mean': [],
        'surrogate_accuracy_mean': [],
        'query_counts': []
    }
    
    for noise_std in noise_levels:
        print(f"\n{'='*60}")
        print(f"NOISE LEVEL: {noise_std}")
        print('='*60)
        
        # 1. Evaluate clean task performance with noise
        noisy_victim = NoisyVictimWrapper(victim_model, noise_std=noise_std)
        noisy_victim.to(device)
        
        clean_accs = []
        for _ in range(num_runs):
            acc = compute_clean_accuracy(noisy_victim, test_loader, device)
            clean_accs.append(acc)
        
        results['clean_accuracy_mean'].append(np.mean(clean_accs))
        results['clean_accuracy_std'].append(np.std(clean_accs))
        print(f"Clean Accuracy: {np.mean(clean_accs):.4f} ± {np.std(clean_accs):.4f}")
        
        # 2. Run BAM attack multiple times
        agreements = []
        fidelities = []
        surrogate_accs = []
        query_counts = []
        
        for run in range(num_runs):
            print(f"\n  Run {run+1}/{num_runs}")
            
            # Initialize BAM evaluator
            evaluator = BAMNoiseEvaluator(
                clean_victim_model=victim_model,
                random_data_generator=random_data_generator,
                num_classes=num_classes,
                model_name=f"noise_eval_{noise_std}"
            )
            
            # Run BAM
            population, query_count = evaluator.run_bam_with_noise(
                noise_std=noise_std,
                **bam_config
            )
            query_counts.append(query_count)
            
            # Prepare training data from population
            X = torch.cat([p[0] for p in population], dim=0)
            y_soft = torch.cat([p[1] for p in population], dim=0)
            y_hard = y_soft.argmax(dim=1)
            
            train_dataset = TensorDataset(X, y_hard)
            train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
            
            # Train surrogate
            surrogate = train_surrogate_fn(train_loader, surrogate_class, device)
            
            # Evaluate
            agreement = compute_agreement_rate(surrogate, victim_model, test_loader, device)
            fidelity = compute_fidelity(surrogate, victim_model, test_loader, device)
            surrogate_acc = compute_clean_accuracy(surrogate, test_loader, device)
            
            agreements.append(agreement)
            fidelities.append(fidelity['prob_mse'])
            surrogate_accs.append(surrogate_acc)
            
            print(f"    Agreement: {agreement:.4f}, Surrogate Acc: {surrogate_acc:.4f}")
            
            # Cleanup
            del surrogate, population
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        results['bam_agreement_mean'].append(np.mean(agreements))
        results['bam_agreement_std'].append(np.std(agreements))
        results['bam_fidelity_mse_mean'].append(np.mean(fidelities))
        results['surrogate_accuracy_mean'].append(np.mean(surrogate_accs))
        results['query_counts'].append(np.mean(query_counts))
        
        print(f"\nBAM Agreement: {np.mean(agreements):.4f} ± {np.std(agreements):.4f}")
    
    # Save results
    import json
    results_file = os.path.join(save_dir, 'noise_defense_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_file}")
    
    # Generate plots
    generate_defense_plots(results, save_dir)
    
    return results


def generate_defense_plots(results: Dict, save_dir: str):
    """Generate publication-quality plots for the paper."""
    
    noise_levels = results['noise_levels']
    
    # ===================
    # MAIN PLOT (Figure for paper)
    # ===================
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Normalize to percentages for easier interpretation
    clean_acc = np.array(results['clean_accuracy_mean']) * 100
    clean_std = np.array(results['clean_accuracy_std']) * 100
    bam_agr = np.array(results['bam_agreement_mean']) * 100
    bam_std = np.array(results['bam_agreement_std']) * 100
    
    # Plot with confidence intervals
    ax.fill_between(noise_levels, clean_acc - clean_std, clean_acc + clean_std,
                    alpha=0.2, color='blue')
    ax.plot(noise_levels, clean_acc, 'b-o', linewidth=2, markersize=8,
            label='Clean Task Accuracy')
    
    ax.fill_between(noise_levels, bam_agr - bam_std, bam_agr + bam_std,
                    alpha=0.2, color='red')
    ax.plot(noise_levels, bam_agr, 'r--s', linewidth=2, markersize=8,
            label='BAM Attack Agreement')
    
    ax.set_xlabel('Noise Standard Deviation (σ)', fontsize=12)
    ax.set_ylabel('Performance (%)', fontsize=12)
    ax.set_title('Impact of Noise Defense on Model Utility vs BAM Effectiveness', 
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 105])
    
    # Add key observation annotation
    # Find where clean accuracy drops by 10%
    baseline_clean = clean_acc[0]
    for i, (c, b) in enumerate(zip(clean_acc, bam_agr)):
        if baseline_clean - c >= 10:  # 10% drop
            ax.annotate(
                f'At 10% accuracy loss,\nBAM still achieves {b:.1f}%',
                xy=(noise_levels[i], c),
                xytext=(noise_levels[i] + 0.05, c + 15),
                fontsize=10,
                arrowprops=dict(arrowstyle='->', color='gray'),
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            )
            break
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'noise_defense_main.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'noise_defense_main.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===================
    # RELATIVE DEGRADATION PLOT
    # ===================
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Calculate relative degradation from baseline
    baseline_clean = results['clean_accuracy_mean'][0]
    baseline_bam = results['bam_agreement_mean'][0]
    
    rel_clean_drop = [(baseline_clean - c) / baseline_clean * 100 
                      for c in results['clean_accuracy_mean']]
    rel_bam_drop = [(baseline_bam - b) / baseline_bam * 100 
                    for b in results['bam_agreement_mean']]
    
    ax.plot(noise_levels, rel_clean_drop, 'b-o', linewidth=2, markersize=8,
            label='Clean Task Degradation')
    ax.plot(noise_levels, rel_bam_drop, 'r--s', linewidth=2, markersize=8,
            label='BAM Attack Degradation')
    
    ax.set_xlabel('Noise Standard Deviation (σ)', fontsize=12)
    ax.set_ylabel('Relative Performance Drop (%)', fontsize=12)
    ax.set_title('Relative Performance Degradation: Clean Task vs BAM Attack', 
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add diagonal reference line (1:1 trade-off)
    max_val = max(max(rel_clean_drop), max(rel_bam_drop))
    ax.plot([0, max_val * 1.1], [0, max_val * 1.1], 'k:', alpha=0.5, 
            label='1:1 Trade-off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'noise_defense_degradation.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'noise_defense_degradation.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # ===================
    # DEFENSE EFFICIENCY RATIO
    # ===================
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Efficiency = how much BAM degrades per unit of clean accuracy lost
    efficiency = []
    for c_drop, b_drop in zip(rel_clean_drop, rel_bam_drop):
        if c_drop > 0.5:  # Avoid division by small numbers
            efficiency.append(b_drop / c_drop)
        else:
            efficiency.append(0)
    
    colors = ['green' if e < 1 else 'red' for e in efficiency]
    bars = ax.bar(range(len(noise_levels)), efficiency, color=colors, alpha=0.7, edgecolor='black')
    
    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=2, label='Break-even (1:1)')
    ax.set_xticks(range(len(noise_levels)))
    ax.set_xticklabels([f'{n:.2f}' for n in noise_levels])
    ax.set_xlabel('Noise Standard Deviation (σ)', fontsize=12)
    ax.set_ylabel('Defense Efficiency Ratio\n(BAM Drop / Clean Drop)', fontsize=12)
    ax.set_title('Defense Efficiency: Values < 1 Mean Defense Hurts Users More Than Attackers',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'noise_defense_efficiency.pdf'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'noise_defense_efficiency.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlots saved to {save_dir}/")


# =============================================================================
# HELPER: GENERIC SURROGATE TRAINING FUNCTION
# =============================================================================

def train_surrogate_simple(
    train_loader: DataLoader,
    model_class: type,
    device: torch.device,
    epochs: int = 30,
    lr: float = 1e-3
) -> nn.Module:
    """Simple training loop for surrogate model."""
    model = model_class().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(epochs):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
    model.eval()
    return model


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    # Initialize config (from your existing code)
    Config()
    
    print("="*70)
    print("NOISE DEFENSE EVALUATION FOR BAM")
    print("Response to Reviewer: Adaptive Defense Analysis")
    print("="*70)
    
    # This is a template - you need to fill in with your actual:
    # 1. Victim model
    # 2. Surrogate model class
    # 3. Test data loader
    # 4. Random data generator function
    
    """
    Example with CIFAR-10:
    
    from your_models import VictimCNN, SurrogateCNN
    from Utility import generate_random_data_cifar_old
    
    # Load victim model
    victim = VictimCNN()
    victim.load_state_dict(torch.load('path/to/victim.pth'))
    
    # Load test data
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    test_dataset = datasets.CIFAR10('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=64)
    
    # Run experiment
    results = run_noise_defense_experiment_full(
        victim_model=victim,
        surrogate_class=SurrogateCNN,
        test_loader=test_loader,
        random_data_generator=generate_random_data_cifar_old,
        num_classes=10,
        noise_levels=[0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3],
        bam_config={
            'generations': 20,
            'k': 300,
            'epsilon': 0.05,
            'population_size': 1000,
            'search_spread': 10
        },
        train_surrogate_fn=train_surrogate_simple,
        num_runs=3,
        save_dir='./noise_defense_results'
    )
    """
    
    print("\nPlease modify this script with your actual models and data.")
    print("See the example usage in the __main__ block.")
