"""
Noise Defense Evaluation for BAM Attack

This script evaluates how BAM performs against adaptive defenses that inject
noise into model predictions. It demonstrates the trade-off between:
1. Clean task performance (legitimate user experience)
2. BAM attack effectiveness

The key finding should be: defenders must significantly harm normal model
performance before meaningfully degrading BAM's effectiveness.

Author: [Your Name]
For PhD Thesis - Response to Reviewer Comment on Adaptive Defenses
"""

import gc
import os
import time
import random
from typing import List, Tuple, Callable, Dict, Any
from statistics import mean

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Import your existing BAM code
from bam.algorithm import BasicModelGeneticAlgorithm
from bam.config import Config


# =============================================================================
# NOISE-INJECTING WRAPPER FOR VICTIM MODEL
# =============================================================================

class NoisyModelWrapper(nn.Module):
    """
    Wraps a victim model and injects noise into its predictions.
    This simulates an API defense mechanism that adds noise to responses
    to thwart model extraction attacks.
    
    :param model: The original victim model
    :param noise_level: Standard deviation of Gaussian noise to add (0 = no noise)
    :param noise_type: Type of noise ('gaussian', 'uniform', 'laplacian')
    """
    
    def __init__(
        self, 
        model: nn.Module, 
        noise_level: float = 0.0,
        noise_type: str = 'gaussian'
    ):
        super().__init__()
        self.model = model
        self.noise_level = noise_level
        self.noise_type = noise_type
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with noise injection on the output probabilities.
        """
        # Get clean predictions
        with torch.no_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)
        
        # Add noise to probabilities
        if self.noise_level > 0:
            probs = self._add_noise(probs)
            # Re-normalize to ensure valid probability distribution
            probs = self._renormalize(probs)
        
        return probs
    
    def _add_noise(self, probs: torch.Tensor) -> torch.Tensor:
        """Add noise based on specified type."""
        if self.noise_type == 'gaussian':
            noise = torch.randn_like(probs) * self.noise_level
        elif self.noise_type == 'uniform':
            noise = (torch.rand_like(probs) - 0.5) * 2 * self.noise_level
        elif self.noise_type == 'laplacian':
            # Laplacian noise for differential privacy style defense
            laplace = torch.distributions.Laplace(0, self.noise_level)
            noise = laplace.sample(probs.shape).to(probs.device)
        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")
        
        return probs + noise
    
    def _renormalize(self, probs: torch.Tensor) -> torch.Tensor:
        """Clip and renormalize to valid probability distribution."""
        # Clip to [0, 1]
        probs = torch.clamp(probs, min=1e-8, max=1.0)
        # Renormalize so each row sums to 1
        probs = probs / probs.sum(dim=1, keepdim=True)
        return probs
    
    def set_noise_level(self, noise_level: float) -> None:
        """Update the noise level."""
        self.noise_level = noise_level


# =============================================================================
# MODIFIED BAM ALGORITHM WITH NOISY MODEL SUPPORT
# =============================================================================

class BAMWithNoisyModel:
    """
    Modified BAM algorithm that works with noisy model wrappers.
    This allows us to evaluate BAM's effectiveness under different noise levels.
    """
    
    def __init__(
        self,
        model: nn.Module,
        random_data_generator_function: Callable,
        num_of_classes: int,
        model_name: str,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model)
        
        self.query_counter = 0
        self.random_data_generator_function = random_data_generator_function
        self.num_of_classes = num_of_classes
        self.model_name = model_name
        
    def run_genetic_algorithm(
        self,
        generations: int,
        k: int,
        epsilon: float,
        population_size: int,
        search_spread: float,
        verbose: bool = True
    ) -> Tuple[List, List[float]]:
        """
        Run the genetic algorithm and return population + fitness history.
        
        Returns:
            population: Final evolved population
            fitness_history: Average fitness per generation (for plotting)
        """
        population = self.generate_population(population_size)
        fitness_history = []
        
        for generation in range(generations):
            gc.collect()
            
            # Evaluate fitness
            fitnesses = self.fitness(population, epsilon)
            fitness_avg = mean(fitnesses)
            fitness_history.append(fitness_avg)
            
            # Select top-k
            top_k_population, _ = self.select(population, fitnesses, k)
            
            # Create new generation with noise/mutation
            new_population = self.create_new_generation_with_noise(
                top_k_population, population, population_size, search_spread
            )
            
            # Get predictions for new population
            population = self.predict_population(new_population)
            
            if verbose and generation % 5 == 0:
                print(f"Generation {generation}: Avg Fitness = {fitness_avg:.5f}")
        
        return population, fitness_history
    
    def generate_population(self, size: int) -> List:
        """Generate initial random population."""
        random_data = self.random_data_generator_function(size)
        return self.predict_population(random_data)
    
    def predict_population(
        self, 
        population: List[torch.Tensor],
        batch_size: int = 100
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Get model predictions for population."""
        num_samples = len(population)
        model_prediction_list = []
        
        for i in range(0, num_samples, batch_size):
            batch = torch.cat(population[i:i + batch_size], dim=0).to(self.device)
            with torch.no_grad():
                batch_prediction = self.model(batch)
            model_prediction_list.append(batch_prediction.cpu())
        
        model_prediction = torch.cat(model_prediction_list, dim=0)
        self.query_counter += model_prediction.shape[0]
        
        list_of_confidence = list(
            torch.split(model_prediction, split_size_or_sections=1, dim=0)
        )
        
        cur_dataset = [
            (population[i], list_of_confidence[i])
            for i in range(len(list_of_confidence))
        ]
        
        return cur_dataset
    
    def fitness(
        self, 
        population: List[Tuple[torch.Tensor, torch.Tensor]], 
        epsilon: float
    ) -> List[float]:
        """
        Evaluate fitness based on prediction confidence.
        Lower max confidence = closer to decision boundary = better fitness.
        """
        predictions_tensor = torch.cat([ind[1] - epsilon for ind in population])
        max_probs, _ = torch.max(predictions_tensor, dim=1)
        new_max_probs = torch.max(max_probs, torch.tensor(0.0))
        
        return [x.item() for x in torch.split(new_max_probs, 1, dim=0)]
    
    def select(
        self, 
        population: List, 
        fitnesses: List[float], 
        k: int
    ) -> Tuple[List, List[Tuple]]:
        """Select top-k individuals with lowest fitness (closest to boundary)."""
        fitnesses_weights = [(i, f) for i, f in enumerate(fitnesses)]
        sorted_fitnesses = sorted(fitnesses_weights, key=lambda x: x[1])
        top_k_fitness = sorted_fitnesses[:k]
        
        top_k_population = [population[x[0]] for x in top_k_fitness]
        top_k_population_with_fitness = [
            (population[x[0]], x[1]) for x in top_k_fitness
        ]
        
        return top_k_population, top_k_population_with_fitness
    
    def create_new_generation_with_noise(
        self,
        top_k_population: List,
        population: List,
        population_size: int,
        search_spread: float,
    ) -> List[torch.Tensor]:
        """Create new generation by mutating top-k individuals."""
        import math
        
        new_population = [x[0] for x in top_k_population]
        
        # Calculate noise bounds
        max_values, _ = torch.max(torch.stack([x[0][0] for x in population]), dim=0)
        min_values, _ = torch.min(torch.stack([x[0][0] for x in population]), dim=0)
        ss_vector = ((max_values - min_values) / search_spread).detach()
        
        population_tensor = torch.cat(new_population)
        population_original_shape = tuple(population_tensor.shape)
        
        factor = math.ceil(float(population_size) / float(len(top_k_population)))
        
        new_population_list = []
        noise_size = 2
        
        for i in range(factor - 1):
            random_number = random.choice([1, -1])
            noise = random_number * (
                noise_size * ss_vector * torch.rand(population_original_shape)
                - 0.5 * noise_size * ss_vector
            )
            new_population_list.append(noise + population_tensor)
        
        splitted_population_list = [
            list(torch.split(x, 1, dim=0)) for x in new_population_list
        ]
        flattened_list = [
            item for sublist in splitted_population_list for item in sublist
        ]
        
        splitted_population = flattened_list + new_population
        new_population = random.sample(splitted_population, population_size)
        
        return new_population


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def evaluate_clean_task_performance(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> Tuple[float, float]:
    """
    Evaluate model's clean task performance.
    
    Returns:
        accuracy: Classification accuracy on test set
        avg_confidence: Average confidence of correct predictions
    """
    model.eval()
    correct = 0
    total = 0
    confidence_sum = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            # Handle both logits and probabilities
            if outputs.max() > 1.0 or outputs.min() < 0.0:
                probs = F.softmax(outputs, dim=1)
            else:
                probs = outputs
            
            _, predicted = torch.max(probs, dim=1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Get confidence for correct predictions
            correct_mask = (predicted == labels)
            if correct_mask.sum() > 0:
                correct_confidences = probs[correct_mask].max(dim=1)[0]
                confidence_sum += correct_confidences.sum().item()
    
    accuracy = correct / total
    avg_confidence = confidence_sum / correct if correct > 0 else 0
    
    return accuracy, avg_confidence


def evaluate_bam_effectiveness(
    noisy_model: NoisyModelWrapper,
    surrogate_model_class: type,
    test_loader: DataLoader,
    random_data_generator: Callable,
    num_classes: int,
    bam_params: Dict[str, Any],
    device: torch.device
) -> Tuple[float, float]:
    """
    Evaluate BAM attack effectiveness at a given noise level.
    
    Returns:
        agreement_rate: How often surrogate agrees with victim on test data
        surrogate_accuracy: Surrogate model's accuracy on test data
    """
    # Run BAM to extract model
    bam = BAMWithNoisyModel(
        model=noisy_model,
        random_data_generator_function=random_data_generator,
        num_of_classes=num_classes,
        model_name="noise_eval"
    )
    
    population, _ = bam.run_genetic_algorithm(
        generations=bam_params['generations'],
        k=bam_params['k'],
        epsilon=bam_params['epsilon'],
        population_size=bam_params['population_size'],
        search_spread=bam_params['search_spread'],
        verbose=False
    )
    
    # Train surrogate model on extracted data
    surrogate = train_surrogate_from_population(
        population=population,
        model_class=surrogate_model_class,
        num_classes=num_classes,
        device=device
    )
    
    # Evaluate surrogate
    agreement_rate, surrogate_accuracy = evaluate_surrogate(
        surrogate=surrogate,
        victim=noisy_model.model,  # Compare with clean victim
        test_loader=test_loader,
        device=device
    )
    
    return agreement_rate, surrogate_accuracy


def train_surrogate_from_population(
    population: List[Tuple[torch.Tensor, torch.Tensor]],
    model_class: type,
    num_classes: int,
    device: torch.device,
    epochs: int = 20
) -> nn.Module:
    """Train a surrogate model on the extracted population data."""
    # Extract inputs and labels from population
    inputs = torch.cat([p[0] for p in population], dim=0)
    soft_labels = torch.cat([p[1] for p in population], dim=0)
    hard_labels = soft_labels.argmax(dim=1)
    
    dataset = TensorDataset(inputs, hard_labels)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # Initialize and train surrogate
    surrogate = model_class().to(device)
    optimizer = torch.optim.Adam(surrogate.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    surrogate.train()
    for epoch in range(epochs):
        for batch_inputs, batch_labels in dataloader:
            batch_inputs = batch_inputs.to(device)
            batch_labels = batch_labels.to(device)
            
            optimizer.zero_grad()
            outputs = surrogate(batch_inputs)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
    
    return surrogate


def evaluate_surrogate(
    surrogate: nn.Module,
    victim: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> Tuple[float, float]:
    """
    Evaluate surrogate model's agreement with victim and accuracy.
    
    Returns:
        agreement_rate: Fraction of samples where surrogate and victim agree
        accuracy: Surrogate's accuracy on test labels
    """
    surrogate.eval()
    victim.eval()
    
    agreements = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            victim_outputs = victim(inputs)
            surrogate_outputs = surrogate(inputs)
            
            victim_preds = victim_outputs.argmax(dim=1)
            surrogate_preds = surrogate_outputs.argmax(dim=1)
            
            agreements += (victim_preds == surrogate_preds).sum().item()
            correct += (surrogate_preds == labels).sum().item()
            total += labels.size(0)
    
    return agreements / total, correct / total


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_noise_defense_experiment(
    victim_model: nn.Module,
    surrogate_model_class: type,
    test_loader: DataLoader,
    random_data_generator: Callable,
    num_classes: int,
    noise_levels: List[float],
    bam_params: Dict[str, Any],
    noise_type: str = 'gaussian',
    num_trials: int = 3
) -> Dict[str, List[float]]:
    """
    Run the complete noise defense evaluation experiment.
    
    Args:
        victim_model: The target model being attacked
        surrogate_model_class: Class to use for surrogate model
        test_loader: Test data loader for evaluation
        random_data_generator: Function to generate random inputs
        num_classes: Number of classification classes
        noise_levels: List of noise standard deviations to test
        bam_params: Dictionary of BAM hyperparameters
        noise_type: Type of noise ('gaussian', 'uniform', 'laplacian')
        num_trials: Number of trials per noise level (for averaging)
    
    Returns:
        Dictionary containing results for plotting
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    victim_model = victim_model.to(device)
    victim_model.eval()
    
    results = {
        'noise_levels': noise_levels,
        'clean_accuracy': [],
        'clean_confidence': [],
        'bam_agreement': [],
        'bam_accuracy': [],
        'clean_accuracy_std': [],
        'bam_agreement_std': [],
    }
    
    for noise_level in noise_levels:
        print(f"\n{'='*60}")
        print(f"Evaluating Noise Level: {noise_level}")
        print(f"{'='*60}")
        
        # Create noisy model wrapper
        noisy_model = NoisyModelWrapper(
            model=victim_model,
            noise_level=noise_level,
            noise_type=noise_type
        )
        
        # Evaluate clean task performance (single evaluation, deterministic given noise)
        trial_accuracies = []
        trial_confidences = []
        for _ in range(num_trials):
            acc, conf = evaluate_clean_task_performance(
                model=noisy_model,
                test_loader=test_loader,
                device=device
            )
            trial_accuracies.append(acc)
            trial_confidences.append(conf)
        
        results['clean_accuracy'].append(np.mean(trial_accuracies))
        results['clean_confidence'].append(np.mean(trial_confidences))
        results['clean_accuracy_std'].append(np.std(trial_accuracies))
        
        print(f"Clean Task Accuracy: {results['clean_accuracy'][-1]:.4f} "
              f"(±{results['clean_accuracy_std'][-1]:.4f})")
        print(f"Clean Task Confidence: {results['clean_confidence'][-1]:.4f}")
        
        # Evaluate BAM effectiveness (multiple trials)
        trial_agreements = []
        trial_bam_accs = []
        
        for trial in range(num_trials):
            print(f"  BAM Trial {trial + 1}/{num_trials}...")
            agreement, bam_acc = evaluate_bam_effectiveness(
                noisy_model=noisy_model,
                surrogate_model_class=surrogate_model_class,
                test_loader=test_loader,
                random_data_generator=random_data_generator,
                num_classes=num_classes,
                bam_params=bam_params,
                device=device
            )
            trial_agreements.append(agreement)
            trial_bam_accs.append(bam_acc)
        
        results['bam_agreement'].append(np.mean(trial_agreements))
        results['bam_accuracy'].append(np.mean(trial_bam_accs))
        results['bam_agreement_std'].append(np.std(trial_agreements))
        
        print(f"BAM Agreement Rate: {results['bam_agreement'][-1]:.4f} "
              f"(±{results['bam_agreement_std'][-1]:.4f})")
        print(f"BAM Surrogate Accuracy: {results['bam_accuracy'][-1]:.4f}")
    
    return results


def plot_noise_defense_results(
    results: Dict[str, List[float]],
    save_path: str = None,
    title: str = "Impact of Noise Defense on Model Utility vs BAM Effectiveness"
):
    """
    Create publication-quality plot showing the trade-off between
    defensive noise and model utility vs attack effectiveness.
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    noise_levels = results['noise_levels']
    
    # Plot clean task accuracy (left y-axis)
    color1 = '#2E86AB'  # Blue
    ax1.set_xlabel('Noise Level (σ)', fontsize=12)
    ax1.set_ylabel('Clean Task Accuracy', color=color1, fontsize=12)
    
    line1 = ax1.errorbar(
        noise_levels, 
        results['clean_accuracy'],
        yerr=results['clean_accuracy_std'],
        color=color1,
        marker='o',
        markersize=8,
        linewidth=2,
        capsize=5,
        label='Clean Task Accuracy'
    )
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim([0, 1.05])
    
    # Create second y-axis for BAM effectiveness
    ax2 = ax1.twinx()
    color2 = '#E94F37'  # Red
    ax2.set_ylabel('BAM Agreement Rate', color=color2, fontsize=12)
    
    line2 = ax2.errorbar(
        noise_levels,
        results['bam_agreement'],
        yerr=results['bam_agreement_std'],
        color=color2,
        marker='s',
        markersize=8,
        linewidth=2,
        capsize=5,
        linestyle='--',
        label='BAM Agreement Rate'
    )
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim([0, 1.05])
    
    # Add legend
    lines = [line1, line2]
    labels = ['Clean Task Accuracy', 'BAM Agreement Rate']
    ax1.legend(lines, labels, loc='lower left', fontsize=10)
    
    # Add title and grid
    plt.title(title, fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Add annotation for key finding
    # Find the noise level where BAM starts to degrade significantly
    for i, (clean_acc, bam_agr) in enumerate(zip(results['clean_accuracy'], 
                                                   results['bam_agreement'])):
        if i > 0 and (results['clean_accuracy'][0] - clean_acc) > 0.1:
            ax1.axvline(x=noise_levels[i], color='gray', linestyle=':', alpha=0.7)
            ax1.annotate(
                f'10% accuracy drop\nBAM still at {bam_agr:.1%}',
                xy=(noise_levels[i], clean_acc),
                xytext=(noise_levels[i] + 0.02, clean_acc + 0.1),
                fontsize=9,
                arrowprops=dict(arrowstyle='->', color='gray')
            )
            break
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()
    
    return fig


def plot_detailed_analysis(
    results: Dict[str, List[float]],
    save_path: str = None
):
    """
    Create a more detailed multi-panel analysis plot.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    noise_levels = results['noise_levels']
    
    # Panel 1: Accuracy comparison
    ax1 = axes[0, 0]
    ax1.plot(noise_levels, results['clean_accuracy'], 'b-o', 
             label='Clean Task Accuracy', linewidth=2, markersize=8)
    ax1.plot(noise_levels, results['bam_accuracy'], 'r--s', 
             label='BAM Surrogate Accuracy', linewidth=2, markersize=8)
    ax1.set_xlabel('Noise Level (σ)')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('(a) Model Accuracy vs Noise Level')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # Panel 2: Agreement rate
    ax2 = axes[0, 1]
    ax2.errorbar(noise_levels, results['bam_agreement'], 
                 yerr=results['bam_agreement_std'],
                 color='green', marker='o', linewidth=2, markersize=8, capsize=5)
    ax2.set_xlabel('Noise Level (σ)')
    ax2.set_ylabel('Agreement Rate')
    ax2.set_title('(b) Surrogate-Victim Agreement vs Noise Level')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.05])
    
    # Panel 3: Relative degradation
    ax3 = axes[1, 0]
    baseline_clean = results['clean_accuracy'][0]
    baseline_bam = results['bam_agreement'][0]
    
    relative_clean = [(baseline_clean - acc) / baseline_clean * 100 
                      for acc in results['clean_accuracy']]
    relative_bam = [(baseline_bam - agr) / baseline_bam * 100 
                    for agr in results['bam_agreement']]
    
    ax3.plot(noise_levels, relative_clean, 'b-o', 
             label='Clean Task Degradation', linewidth=2, markersize=8)
    ax3.plot(noise_levels, relative_bam, 'r--s', 
             label='BAM Degradation', linewidth=2, markersize=8)
    ax3.set_xlabel('Noise Level (σ)')
    ax3.set_ylabel('Relative Degradation (%)')
    ax3.set_title('(c) Relative Performance Degradation')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Panel 4: Trade-off ratio
    ax4 = axes[1, 1]
    # Calculate "defense efficiency": how much BAM degrades per unit of clean accuracy lost
    defense_efficiency = []
    for i in range(len(noise_levels)):
        if relative_clean[i] > 0.1:  # Avoid division by very small numbers
            efficiency = relative_bam[i] / relative_clean[i]
        else:
            efficiency = 0
        defense_efficiency.append(efficiency)
    
    ax4.bar(range(len(noise_levels)), defense_efficiency, color='purple', alpha=0.7)
    ax4.set_xticks(range(len(noise_levels)))
    ax4.set_xticklabels([f'{n:.2f}' for n in noise_levels], rotation=45)
    ax4.set_xlabel('Noise Level (σ)')
    ax4.set_ylabel('Defense Efficiency Ratio')
    ax4.set_title('(d) Defense Efficiency (BAM Degradation / Clean Degradation)')
    ax4.axhline(y=1.0, color='red', linestyle='--', 
                label='Break-even (1:1 trade-off)')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Detailed plot saved to {save_path}")
    
    plt.show()
    
    return fig


# =============================================================================
# EXAMPLE USAGE WITH CIFAR-10
# =============================================================================

class SimpleCNN(nn.Module):
    """Simple CNN for CIFAR-10 (example victim/surrogate architecture)."""
    
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def generate_random_cifar_data(num_images: int) -> List[torch.Tensor]:
    """Generate random CIFAR-sized images."""
    return [torch.rand(1, 3, 32, 32) for _ in range(num_images)]


def run_example_experiment():
    """
    Run the complete experiment with example/synthetic data.
    Replace with your actual victim model and test data.
    """
    print("="*70)
    print("NOISE DEFENSE EVALUATION EXPERIMENT")
    print("Evaluating BAM robustness against noise injection defense")
    print("="*70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create synthetic victim model (replace with your trained model)
    print("\nInitializing victim model...")
    victim_model = SimpleCNN(num_classes=10)
    # In practice, load your pre-trained victim model here:
    # victim_model.load_state_dict(torch.load('path/to/victim_model.pth'))
    victim_model.to(device)
    victim_model.eval()
    
    # Create synthetic test data (replace with your actual test data)
    print("Creating synthetic test data...")
    test_inputs = torch.rand(500, 3, 32, 32)
    test_labels = torch.randint(0, 10, (500,))
    test_dataset = TensorDataset(test_inputs, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Define noise levels to test
    noise_levels = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
    
    # BAM parameters (reduced for faster demo - increase for real experiments)
    bam_params = {
        'generations': 10,      # Use 20-40 for real experiments
        'k': 100,               # Use 300-1000 for real experiments
        'epsilon': 0.05,
        'population_size': 500, # Use 1000-5000 for real experiments
        'search_spread': 10
    }
    
    print(f"\nNoise levels to test: {noise_levels}")
    print(f"BAM parameters: {bam_params}")
    
    # Run experiment
    results = run_noise_defense_experiment(
        victim_model=victim_model,
        surrogate_model_class=SimpleCNN,
        test_loader=test_loader,
        random_data_generator=generate_random_cifar_data,
        num_classes=10,
        noise_levels=noise_levels,
        bam_params=bam_params,
        noise_type='gaussian',
        num_trials=2  # Use 3-5 for real experiments
    )
    
    # Save results
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE - RESULTS SUMMARY")
    print("="*70)
    
    print("\nNoise Level | Clean Acc | BAM Agreement | Ratio")
    print("-" * 55)
    for i, noise in enumerate(results['noise_levels']):
        clean_acc = results['clean_accuracy'][i]
        bam_agr = results['bam_agreement'][i]
        ratio = bam_agr / clean_acc if clean_acc > 0 else 0
        print(f"   {noise:.3f}    |   {clean_acc:.3f}   |     {bam_agr:.3f}     | {ratio:.3f}")
    
    # Create plots
    print("\nGenerating plots...")
    plot_noise_defense_results(
        results, 
        save_path='noise_defense_main_plot.png',
        title='Impact of Noise Defense on Model Utility vs BAM Effectiveness'
    )
    
    plot_detailed_analysis(
        results,
        save_path='noise_defense_detailed_analysis.png'
    )
    
    # Save raw results
    import json
    with open('noise_defense_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("Results saved to noise_defense_results.json")
    
    return results


if __name__ == "__main__":
    results = run_example_experiment()
