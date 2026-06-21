import gc
import math
import os
import random
import time
from collections import defaultdict
from statistics import mean
from typing import List, Tuple, Callable, Dict, Optional

import numpy as np
import torch
from torch import nn

from bam.config import Config


class GenerationMemory:
    """
    Memory brain that tracks class statistics and sample quality across generations.
    Enables strategic sampling from historical generations to maintain class diversity
    while preserving focus on decision boundary exploration.
    """

    def __init__(self, num_classes: int, enable_multipath: bool = True):
        """
        Initialize the generation memory brain.

        :param num_classes: Number of classes in the classification task
        :param enable_multipath: Enable multi-path exploration with historical sampling
        """
        self.num_classes = num_classes
        self.enable_multipath = enable_multipath

        # Track statistics for each generation
        self.generation_stats: Dict[int, Dict] = {}

        # Track which classes appeared in which generations
        self.class_generation_map: Dict[int, List[int]] = defaultdict(list)

        # Track last appearance of each class
        self.class_last_seen: Dict[int, int] = {}

        # Track best generation for each class (lowest avg fitness)
        self.class_best_generation: Dict[int, Tuple[int, float]] = {}

        # Configuration
        self.missing_class_threshold = 5  # Trigger injection after N generations
        self.dominance_threshold = 0.30  # Trigger when one class > 30% of population
        self.injection_ratio = 0.10  # Replace 10% of top-k with historical samples
        self.fitness_percentile_threshold = 0.20  # Only inject samples from top 20% fitness

    def record_generation(self, generation: int, population: List[Tuple[torch.Tensor, torch.Tensor]],
                         fitnesses: List[float], file_path: str):
        """
        Record statistics for a generation.

        :param generation: Generation number
        :param population: Population with (input, prediction) tuples
        :param fitnesses: Fitness values for each sample
        :param file_path: Path where generation is saved on disk
        """
        if not self.enable_multipath:
            return

        # Extract predictions and compute statistics
        predictions = torch.cat([item[1] for item in population], dim=0)
        predicted_classes = torch.argmax(predictions, dim=1).cpu().numpy()
        max_probs = torch.max(predictions, dim=1)[0].cpu().numpy()

        # Track class statistics
        class_stats = {}
        for class_id in range(self.num_classes):
            class_mask = predicted_classes == class_id
            class_count = np.sum(class_mask)

            if class_count > 0:
                # Get indices of samples for this class
                class_indices = np.where(class_mask)[0].tolist()

                # Get fitness values for this class
                class_fitnesses = [fitnesses[i] for i in class_indices]

                # Sort by fitness (lower is better) and keep top samples
                sorted_indices = sorted(class_indices, key=lambda i: fitnesses[i])
                top_n = max(1, int(len(sorted_indices) * self.fitness_percentile_threshold))
                best_sample_indices = sorted_indices[:top_n]

                class_stats[class_id] = {
                    'count': int(class_count),
                    'avg_fitness': float(np.mean(class_fitnesses)),
                    'min_fitness': float(np.min(class_fitnesses)),
                    'avg_confidence': float(np.mean(max_probs[class_mask])),
                    'best_sample_indices': best_sample_indices,
                    'all_indices': class_indices
                }

                # Update tracking
                self.class_generation_map[class_id].append(generation)
                self.class_last_seen[class_id] = generation

                # Update best generation for this class
                avg_fitness = class_stats[class_id]['avg_fitness']
                if class_id not in self.class_best_generation or avg_fitness < self.class_best_generation[class_id][1]:
                    self.class_best_generation[class_id] = (generation, avg_fitness)

        # Store generation metadata
        self.generation_stats[generation] = {
            'file_path': file_path,
            'class_stats': class_stats,
            'total_samples': len(population),
            'avg_fitness': float(np.mean(fitnesses)),
            'unique_classes': len(class_stats)
        }

    def detect_class_dominance(self, generation: int, population: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict:
        """
        Detect if certain classes dominate and identify underrepresented classes.

        :param generation: Current generation number
        :param population: Current population
        :return: Dictionary with dominance analysis
        """
        if not self.enable_multipath or generation < self.missing_class_threshold:
            return {'should_inject': False, 'reason': 'Too early or multipath disabled'}

        # Analyze current population
        predictions = torch.cat([item[1] for item in population], dim=0)
        predicted_classes = torch.argmax(predictions, dim=1).cpu().numpy()

        class_counts = defaultdict(int)
        for cls in predicted_classes:
            class_counts[cls] += 1

        total_samples = len(predicted_classes)

        # Check for dominance
        max_class = max(class_counts, key=class_counts.get) if class_counts else -1
        max_class_ratio = class_counts[max_class] / total_samples if total_samples > 0 else 0

        # Find missing classes
        missing_classes = []
        for class_id in range(self.num_classes):
            if class_id in self.class_last_seen:
                generations_missing = generation - self.class_last_seen[class_id]
                if generations_missing >= self.missing_class_threshold:
                    missing_classes.append(class_id)
            else:
                # Class never seen
                missing_classes.append(class_id)

        # Determine if injection is needed
        should_inject = (max_class_ratio > self.dominance_threshold and len(missing_classes) > 0)

        return {
            'should_inject': should_inject,
            'dominant_class': int(max_class),
            'dominant_ratio': float(max_class_ratio),
            'missing_classes': missing_classes,
            'unique_classes_now': len(class_counts),
            'reason': f'Dominance: {max_class_ratio:.2%}, Missing: {len(missing_classes)} classes'
        }

    def get_historical_samples_for_injection(self, target_classes: List[int], num_samples: int,
                                            data_directory: str, model_name: str, total_generations: int) -> Optional[List[Tuple[torch.Tensor, torch.Tensor, float]]]:
        """
        Load high-quality historical samples for underrepresented classes.

        :param target_classes: Classes to load samples for
        :param num_samples: Total number of samples to load
        :param data_directory: Base directory for saved generations
        :param model_name: Model name for path construction
        :param total_generations: Total generations for path construction
        :return: List of (input, prediction, fitness) tuples or None if loading fails
        """
        if not self.enable_multipath or len(target_classes) == 0:
            return None

        samples_to_load = []
        samples_per_class = max(1, num_samples // len(target_classes))

        for class_id in target_classes:
            if class_id not in self.class_best_generation:
                continue

            best_gen, best_fitness = self.class_best_generation[class_id]

            if best_gen not in self.generation_stats:
                continue

            gen_stats = self.generation_stats[best_gen]
            if class_id not in gen_stats['class_stats']:
                continue

            class_stats = gen_stats['class_stats'][class_id]
            best_indices = class_stats['best_sample_indices'][:samples_per_class]

            samples_to_load.append({
                'generation': best_gen,
                'class_id': class_id,
                'indices': best_indices,
                'file_path': gen_stats['file_path'],
                'avg_fitness': class_stats['avg_fitness']
            })

        if len(samples_to_load) == 0:
            return None

        # Load samples from disk
        historical_samples = []
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        for sample_info in samples_to_load:
            try:
                file_path = sample_info['file_path']
                indices = sample_info['indices']

                # Load from disk
                inputs = np.load(file_path + "_input.npy", mmap_mode='r')
                labels = np.load(file_path + "_labels.npy", mmap_mode='r')

                for idx in indices:
                    if idx < len(inputs):
                        input_tensor = torch.from_numpy(inputs[idx]).float().to(device)
                        label_tensor = torch.from_numpy(labels[idx]).float().to(device)

                        # Ensure proper shapes
                        if input_tensor.dim() == 3:
                            input_tensor = input_tensor.unsqueeze(0)
                        if label_tensor.dim() == 1:
                            label_tensor = label_tensor.unsqueeze(0)

                        historical_samples.append((input_tensor, label_tensor, sample_info['avg_fitness']))

            except Exception as e:
                print(f"Warning: Failed to load samples from generation {sample_info['generation']}: {e}")
                continue

        return historical_samples if len(historical_samples) > 0 else None

    def get_status_report(self, generation: int) -> str:
        """Generate a status report for the memory brain."""
        if not self.enable_multipath:
            return "Multi-path exploration: DISABLED"

        report = [
            f"\n{'='*80}",
            f"🧠 GENERATION MEMORY BRAIN STATUS - Generation {generation}",
            f"{'='*80}",
            f"Tracked generations: {len(self.generation_stats)}",
            f"Classes discovered: {len(self.class_last_seen)}/{self.num_classes}",
            f"\nClass Coverage:",
        ]

        # Show class coverage
        for class_id in range(min(10, self.num_classes)):  # Show first 10 classes
            if class_id in self.class_last_seen:
                last_seen = self.class_last_seen[class_id]
                best_gen, best_fitness = self.class_best_generation.get(class_id, (0, 0))
                gens_since = generation - last_seen
                report.append(f"  Class {class_id:2d}: Last seen gen {last_seen:3d} ({gens_since} ago), Best: gen {best_gen} (fitness={best_fitness:.4f})")
            else:
                report.append(f"  Class {class_id:2d}: Never seen")

        if self.num_classes > 10:
            report.append(f"  ... and {self.num_classes - 10} more classes")

        report.append(f"{'='*80}\n")
        return '\n'.join(report)


class BasicModelGeneticAlgorithm:
    """
    A model extraction method that uses genetic algorithms to reverse engineer black-box models without assumptions
    about the victim's training data. This class is tailored for extracting neural network models used in
    classification tasks.

    The genetic algorithm simulates natural selection through random data mutations and selections,
    enabling the exploration and exploitation of the input space to effectively approximate the decision boundaries
    of black-box models. Optimized to leverage the parallel computation capabilities of GPUs, this class enhances
    performance and efficiency during the model extraction process.

    :param model (torch.nn.Module): The neural network model that will be victim. This model is expected to be a
             pre-trained classifier whose decision-making process is to be studied or replicated.
    :param random_data_generator_function (callable): Function to generate random data for model inputs. It initiates
            the genetic algorithm with a diverse set of inputs to optimize the model behavior.
    :param num_of_classes (int): Specifies the number of distinct classes the model can classify. It is crucial for
            configuring the output dimensions of any surrogate models used during extraction.
    :param model_name (str): A descriptive name for the model used for logging and managing output files during the
            extraction process.
    """

    def __init__(
        self,
        model: "VictimModel",
        random_data_generator_function: Callable,
        num_of_classes: int,
        model_name: str,
        skip_disk_save: bool = False,
        save_generations_to_disk: bool = False,
        temp_save_dir: str = None,
        track_class_distribution: bool = False,
        enable_multipath: bool = True,
    ) -> None:
        # Initialize device to CUDA if available, else CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

        # Enable DataParallel if multiple GPUs are available AND model not already wrapped
        if torch.cuda.is_available() and not isinstance(model, nn.DataParallel):
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            self.model = nn.DataParallel(self.model, device_ids=gpu_list)

        # Initialize query counter and loss function
        self.query_counter = 0

        # Set the data generator, number of classes, and model name
        self.random_data_generator_function = random_data_generator_function
        self.num_of_classes = num_of_classes
        self.model_name = model_name
        self.skip_disk_save = skip_disk_save  # Skip disk saving for speed (e.g., during parameter search)
        self.save_generations_to_disk = save_generations_to_disk  # Save each generation to disk to prevent GPU OOM
        self.temp_save_dir = temp_save_dir  # Directory for temporary generation files
        self.track_class_distribution = track_class_distribution  # Track cumulative class counts

        # Initialize cumulative class counter if tracking is enabled
        if self.track_class_distribution:
            self.cumulative_class_counts = np.zeros(num_of_classes, dtype=np.int64)

        # Initialize generation memory brain for multi-path exploration
        self.generation_memory = GenerationMemory(num_of_classes, enable_multipath=enable_multipath)
        if enable_multipath:
            print(f"🧠 Multi-path exploration ENABLED - Memory brain initialized for {num_of_classes} classes")

        # Create temp directory if needed
        if self.save_generations_to_disk:
            if not self.temp_save_dir:
                self.temp_save_dir = f"/tmp/bam_generations_{model_name}"
            os.makedirs(self.temp_save_dir, exist_ok=True)
            print(f"Temporary generations will be saved to: {self.temp_save_dir}")

    def run_genetic_algorithm(
        self,
        generations: int,
        k: int,
        epsilon: float,
        population_size: int,
        search_spread: float,
    ) -> List:
        """
        Executes the genetic algorithm over a specified number of generations, evolving the population
        towards optimal solutions as defined by the fitness function.

        Multi-path exploration: The algorithm now maintains a memory of class distributions across
        generations and can inject high-quality samples from historical generations to maintain
        class diversity while focusing on decision boundary exploration.

        :param generations: The total number of generations to evolve through.
        :param k: The number of top individuals to select for breeding in each generation.
        :param epsilon: A parameter used in the fitness function to adjust model output probabilities.
        :param population_size: The number of individuals in each generation.
        :param search_spread: The variance or spread of the noise added during generation mutation.
        :return: The final evolved population after all generations have been processed.
        """
        population = self.generate_population(population_size, generations)

        # Statistics tracking
        injection_count = 0
        total_injected_samples = 0

        for generation in range(generations):
            start_time = time.time()  # Timing each generation for performance metrics

            # Evaluate the fitness of each individual in the population
            fitnesses = self.fitness(population, epsilon)
            fitness_avg = mean(fitnesses)  # Calculate average fitness for analytics

            # Record generation in memory brain
            data_directory = Config.instance["data_directory"]
            file_path = f"{data_directory}/{self.model_name}/{generations}_generations/Toward_proxy_dataset_confidence_{generations}_batch_{generation}"
            self.generation_memory.record_generation(generation, population, fitnesses, file_path)

            # Detect class dominance and determine if historical injection is needed
            dominance_info = self.generation_memory.detect_class_dominance(generation, population)

            # Select the top k individuals based on their fitness
            top_k_population, top_k_population_with_fitness = self.select(
                population, fitnesses, k
            )

            # Multi-path exploration: Inject historical samples if needed
            if dominance_info['should_inject']:
                print(f"\n🔄 Multi-path injection triggered at generation {generation}")
                print(f"   Reason: {dominance_info['reason']}")
                print(f"   Missing classes: {dominance_info['missing_classes'][:10]}...")  # Show first 10

                num_to_inject = int(k * self.generation_memory.injection_ratio)
                historical_samples = self.generation_memory.get_historical_samples_for_injection(
                    target_classes=dominance_info['missing_classes'],
                    num_samples=num_to_inject,
                    data_directory=data_directory,
                    model_name=self.model_name,
                    total_generations=generations
                )

                if historical_samples is not None and len(historical_samples) > 0:
                    # Replace weakest samples in top-k with historical samples
                    # Sort top_k by fitness (higher fitness = worse, so take from end)
                    top_k_with_fitness_list = list(top_k_population_with_fitness)
                    top_k_with_fitness_list.sort(key=lambda x: x[1])  # Sort by fitness ascending

                    # Determine how many to replace (don't replace best samples)
                    num_actual_inject = min(len(historical_samples), num_to_inject)
                    num_to_keep = k - num_actual_inject

                    # Keep best samples, inject historical samples
                    kept_samples = [item[0] for item in top_k_with_fitness_list[:num_to_keep]]
                    injected_samples = [(item[0], item[1]) for item in historical_samples[:num_actual_inject]]

                    # Combine
                    top_k_population = kept_samples + injected_samples

                    injection_count += 1
                    total_injected_samples += num_actual_inject

                    print(f"   ✓ Injected {num_actual_inject} historical samples (replaced {num_actual_inject} weakest from top-{k})")

                    # Cleanup
                    del historical_samples, kept_samples, injected_samples

            # CRITICAL: Free memory immediately after selection and injection
            del fitnesses, top_k_population_with_fitness
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Create a new generation by mutating the selected top k individuals
            new_population = self.create_new_generation_with_noise(
                top_k_population, population, population_size, search_spread
            )

            # CRITICAL: Free old population and top_k immediately
            del top_k_population, population
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Update the population for the next generation
            population = self.predict_and_create_proxy_dataset(
                new_population, generation + 1, generations
            )

            # CRITICAL: Free new_population after creating proxy dataset
            del new_population
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            gc.collect()  # Final garbage collection for the loop

            finish_time = time.time()
            total_time = finish_time - start_time

            # MEMORY MONITORING: Track GPU and CPU RAM usage
            gpu_mem_allocated = 0
            gpu_mem_free = 0
            if torch.cuda.is_available():
                gpu_mem_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                gpu_total = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
                gpu_mem_free = gpu_total - gpu_mem_allocated  # GB

            # CPU RAM monitoring
            import psutil
            process = psutil.Process()
            cpu_ram_gb = process.memory_info().rss / 1024**3  # GB

            print(
                f"Gen {generation}: fitness={fitness_avg:.5f}, time={total_time:.1f}s | "
                f"GPU: {gpu_mem_allocated:.1f}GB used, {gpu_mem_free:.1f}GB free | CPU: {cpu_ram_gb:.1f}GB"
            )

            # CUMULATIVE CLASS TRACKING: Update class counts across all generations
            if self.track_class_distribution:
                # Extract predicted classes from this generation (on GPU for speed)
                predictions = torch.cat([item[1] for item in population], dim=0)
                predicted_classes = torch.argmax(predictions, dim=1)
                gen_class_counts = torch.bincount(predicted_classes, minlength=self.num_of_classes)

                # Add to cumulative counts (on CPU)
                self.cumulative_class_counts += gen_class_counts.cpu().numpy()

                # Show cumulative coverage so far
                cumulative_classes_covered = np.count_nonzero(self.cumulative_class_counts)
                coverage_pct = (cumulative_classes_covered / self.num_of_classes) * 100
                print(f"  → Cumulative coverage: {cumulative_classes_covered}/{self.num_of_classes} classes ({coverage_pct:.1f}%)")

                del predictions, predicted_classes, gen_class_counts
                torch.cuda.empty_cache()

            # Print memory brain status periodically
            if generation > 0 and generation % 10 == 0:
                print(self.generation_memory.get_status_report(generation))

            # AGGRESSIVE MEMORY CLEANUP: Force synchronization and cleanup
            if torch.cuda.is_available():
                torch.cuda.synchronize()  # Wait for all GPU operations to complete
                torch.cuda.empty_cache()
            gc.collect()

        # Final summary
        if self.generation_memory.enable_multipath:
            print(f"\n{'='*80}")
            print(f"🧠 MULTI-PATH EXPLORATION SUMMARY")
            print(f"{'='*80}")
            print(f"Total historical injections: {injection_count}")
            print(f"Total samples injected: {total_injected_samples}")
            print(f"Classes discovered: {len(self.generation_memory.class_last_seen)}/{self.num_of_classes}")
            print(self.generation_memory.get_status_report(generations))

        return population

    def fitness(
        self, population: List[Tuple[torch.Tensor, torch.Tensor]], epsilon: float
    ) -> List[float]:
        """
        Evaluate the fitness of each individual in a population based on the model's output confidence levels.

        The goal of this fitness function is to adjust the confidence levels of the model's predictions so they are as close
        to a uniform distribution as possible. This is achieved by minimizing the maximum probability among the predicted
        class probabilities for each sample, post an epsilon adjustment. A lower maximum probability post-adjustment
        indicates a distribution closer to uniform, reflecting higher fitness.

        :param population: A list where each tuple contains an individual's data and the model's prediction
                           for that data.
        :param epsilon: A small value subtracted from predictions to adjust confidence levels.
        :return: A list of fitness values for each individual in the population, where each fitness value
                 is represented as a float indicating the adjusted maximum probability.
        """
        # Concatenate tensors of adjusted predictions
        predictions_tensor = torch.cat([ind[1] - epsilon for ind in population])

        # Compute the maximum probability for each prediction across classes
        max_probs, _ = torch.max(predictions_tensor, dim=1)

        # Ensure fitness values are non-negative by taking the maximum with zero
        new_max_probs = torch.max(max_probs, torch.tensor(0.0, device=self.device))

        # Convert tensor of fitness values to a list of floats for easier handling
        list_of_fitnesses = [
            x.item()
            for x in torch.split(new_max_probs, split_size_or_sections=1, dim=0)
        ]

        return list_of_fitnesses

    def generate_population(self, size: int, generations: int) -> List:
        """
        Generate a population of model data based on random data inputs. This method creates a proxy dataset by
        generating random data, predicting outputs using the model, and processing the results to create a population
        for use in the genetic algorithm.

        The population is intended for further genetic algorithm operations, where the goal is to evolve the population
        towards a more optimal set of inputs with respect to the model's fitness criteria.

        :param size: The number of individuals in the population. This determines the number of random data points generated.
        :param generations: The number of generations for which the population is to be evolved. This parameter is used
                            within the `predict_and_create_proxy_dataset` to track generational data.
        :return: A list representing the population, where each element is generated by the model predictions based on
                 random data inputs.
        """
        # Generate random data for the initial population
        random_data = self.random_data_generator_function(size)

        # Predict outputs and create the initial proxy dataset for the genetic algorithm
        population = self.predict_and_create_proxy_dataset(random_data, 0, generations)

        return population

    def select(
        self, population: List, fitnesses: List[float], k: int
    ) -> Tuple[List, List[Tuple]]:
        """
        Select the top k individuals from the population based on their fitness. This method sorts the population
        by fitness and returns the best k individuals for further genetic operations.

        :param population: The current population of individuals. Each individual is assumed to be a data point
                           that can be evaluated by the model.
        :param fitnesses: A list of fitness scores corresponding to each individual in the population.
                          Higher scores indicate better fitness.
        :param k: The number of top individuals to select from the population.
        :return: A tuple containing two lists:
                 - The first list comprises the top k individuals from the population.
                 - The second list consists of tuples, each containing an individual and its corresponding fitness score.
        """
        # Pair each individual with its corresponding fitness and create a list of tuples
        fitnesses_weights = [(i, f) for i, f in enumerate(fitnesses)]

        # Sort the list of tuples by fitness in ascending order
        sorted_fitnesses = sorted(fitnesses_weights, key=lambda x: x[1])

        # Extract the top k individuals with the highest fitness
        top_k_fitness = sorted_fitnesses[:k]

        # Retrieve the top k individuals from the population
        top_k_population = [population[x[0]] for x in top_k_fitness]

        # Create a list of tuples for the top k individuals with their fitness values
        top_k_population_with_fitness = [
            (population[x[0]], x[1]) for x in top_k_fitness
        ]

        return top_k_population, top_k_population_with_fitness

    def predict_and_create_proxy_dataset(
        self, population: List[torch.Tensor], cur_generation: int, generations: int
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Processes a population through the model to predict outputs and creates a proxy dataset from these predictions.
        The method manages batch processing of data, collates model predictions, and stores the result to disk.

        MEMORY OPTIMIZED: Uses inference_mode + autocast + immediate CPU transfer to minimize GPU memory usage.

        :param population: A list of tensors representing the current population's input data.
        :param cur_generation: The current generation number, used for tracking and logging.
        :param generations: The total number of generations expected, used for directory structuring.
        :return: A list where each tuple contains a tensor from the population and its corresponding model prediction.
        """
        # Determine the appropriate batch size based on configuration and population size
        max_batch_size = Config.instance["genetic_alg_prediction_max_batch_size"]
        batch_size = (
            max_batch_size if len(population) > max_batch_size else len(population)
        )
        num_samples = len(population)

        model_prediction_list = []

        # Process population in batches with memory-efficient inference
        for i in range(0, num_samples, batch_size):
            batch = torch.cat(population[i : i + batch_size], dim=0).to(self.device)

            # CRITICAL OPTIMIZATION: Use inference_mode + autocast to reduce memory
            # - inference_mode: Disables autograd, saves ~30-40% memory
            # - autocast(bfloat16): Uses mixed precision, saves ~50% memory
            if torch.cuda.is_available():
                with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    batch_prediction = self.model(batch)
                # Convert bfloat16 back to float32 on GPU (needed for fitness calculations)
                # Keep on GPU for now - will move to CPU only when saving to disk
                model_prediction_list.append(batch_prediction.detach().float())
            else:
                with torch.inference_mode():
                    batch_prediction = self.model(batch)
                model_prediction_list.append(batch_prediction.detach())

            # Free batch immediately
            del batch, batch_prediction
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Concatenate all batch predictions into a single tensor (stays on GPU for fitness calc)
        model_prediction = torch.cat(model_prediction_list, dim=0)

        # Free the list of batches
        del model_prediction_list
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.query_counter += model_prediction.shape[
            0
        ]  # Update query counter with the number of samples processed

        # Convert model predictions into a list of tensors
        list_of_confidence = list(
            torch.split(model_prediction, split_size_or_sections=1, dim=0)
        )

        # MEMORY FIX: Clone input tensors to break references to the input population
        # Without clone, cur_dataset keeps references to old tensors causing ~4GB/gen accumulation
        # Clone creates new memory, breaking the reference chain
        cur_dataset = [
            (population[i].detach().clone(), list_of_confidence[i].detach())
            for i in range(len(list_of_confidence))
        ]

        # Free the input population and intermediate tensors immediately
        del population, model_prediction, list_of_confidence
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Save the dataset to file (skip if flag is set for speed)
        if not self.skip_disk_save:
            # Prepare directory for saving the dataset
            data_directory = Config.instance["data_directory"]
            directory = f"{data_directory}/{self.model_name}/{generations}_generations"
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"Directory '{directory}' created.")

            # Save the dataset to file (tensors will be moved to CPU during save)
            file_path_confidence = f"{directory}/Toward_proxy_dataset_confidence_{generations}_batch_{cur_generation}"
            save_tensor_list_to_file(cur_dataset, file_path_confidence)

            # After saving, explicitly free any CPU copies that may have been created
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Clear GPU cache if available to optimize memory usage
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return cur_dataset

    def create_new_generation_with_noise(
        self,
        top_k_population: List[torch.Tensor],
        population: List[torch.Tensor],
        population_size: int,
        search_spread: float,
    ) -> List[torch.Tensor]:
        """
        Generate a new population by introducing noise to the top individuals from the previous generation.
        This simulates mutation in genetic algorithms, helping to explore new areas of the model boundaries prevent
        premature convergence.

        :param top_k_population: The top individuals from the previous generation that have been selected for breeding.
        :param population: The entire population from the previous generation, used for calculating noise bounds.
        :param population_size: The desired size of the new population to be generated.
        :param search_spread: Controls the magnitude of the noise relative to the data spread; larger values result in smaller noise.
        :return: The newly generated population of the same size as defined by `population_size`.
        """
        # Retrieve only the tensor data from the top_k_population
        new_population = [x[0] for x in top_k_population]

        # Calculate the maximum and minimum values across all features in the population
        # MEMORY OPTIMIZED: Compute incrementally instead of stacking entire population
        # For 10K images, stacking tries to allocate another 16GB!
        batch_size = 500
        max_values = None
        min_values = None

        for i in range(0, len(population), batch_size):
            batch_end = min(i + batch_size, len(population))
            batch_stack = torch.stack([population[j][0][0] for j in range(i, batch_end)], dim=0)

            batch_max, _ = torch.max(batch_stack, dim=0)
            batch_min, _ = torch.min(batch_stack, dim=0)

            if max_values is None:
                max_values = batch_max
                min_values = batch_min
            else:
                max_values = torch.max(max_values, batch_max)
                min_values = torch.min(min_values, batch_min)

            del batch_stack, batch_max, batch_min

        # Define the scale of the noise to be added based on the feature range and the search spread
        ss_vector = ((max_values - min_values) / search_spread).detach()

        # Stack the tensors from new_population to form a single tensor
        population_tensor = torch.cat(new_population)
        population_original_shape = tuple(population_tensor.shape)

        # Calculate the number of copies needed to reach the desired population size
        factor = math.ceil((float(population_size) / float(len(top_k_population))))

        new_population_list = []

        # Generate new individuals by applying scaled noise
        noise_size = 2  # Determines the magnitude of the noise
        for i in range(factor - 1):
            random_number = random.choice([1, -1])
            # FIXED: Generate noise on same device as population to avoid CPU/GPU copies
            noise = random_number * (
                noise_size * ss_vector * torch.rand(population_original_shape, device=population_tensor.device)
                - 0.5 * noise_size * ss_vector
            )
            new_population_list.append(noise + population_tensor)

        # Split the list of noisy population tensors back into individual tensors
        splitted_population_list = [
            list(torch.split(x, 1, dim=0)) for x in new_population_list
        ]
        flattened_list = [
            item for sublist in splitted_population_list for item in sublist
        ]

        # Free large tensors immediately
        del new_population_list, splitted_population_list, population_tensor, ss_vector, max_values, min_values
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Combine the new noisy individuals with the original top individuals
        splitted_population = flattened_list + new_population

        # Randomly sample from the combined list to form the final new population
        final_population = random.sample(splitted_population, population_size)

        # Free the combined list
        del splitted_population, flattened_list, new_population
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return final_population

    def update_query_counter(self, amount: int) -> None:
        """
        Increment the query counter by a specified amount. This method is used to track the number of queries or
        model evaluations made, which can be crucial for understanding the computational cost or for adhering to
        query budgets in optimization processes.

        :param amount: The amount by which to increment the query counter.
        :return: None
        """
        # Increase the query counter by the specified amount
        self.query_counter += amount


def save_tensor_list_to_file(tensor_list: List, file_path: str) -> None:
    """
    Saves a list of tensor pairs to separate NumPy files, one for inputs and one for labels. This function is
    useful for persisting model data to disk for later use (training the surrogate model).

    MEMORY OPTIMIZED: Processes data in batches to avoid CPU RAM spikes when saving GPU tensors.

    :param tensor_list: A list where each tuple contains two elements:
        1. A tensor representing the input data to a model.
        2. A tensor representing the labels.
    :param file_path: The base file path to which the input and label files will be saved. This path will be
        appended with suffixes '_input' and '_labels' for saving the respective files.
    :return: None
    """
    # CRITICAL MEMORY OPTIMIZATION: Use memory-mapped files to avoid CPU RAM accumulation
    # For 10K Food-101 images, accumulating in a list uses ~17GB CPU RAM even with batching
    # Memory-mapped files write directly to disk with minimal RAM usage

    if len(tensor_list) == 0:
        return

    # Get shapes by inspecting first element
    first_input = tensor_list[0][0].detach().cpu().numpy()
    first_label = tensor_list[0][1].detach().cpu().numpy() if hasattr(tensor_list[0][1], "detach") else np.array([tensor_list[0][1]])

    input_shape = (len(tensor_list),) + first_input.shape
    label_shape = (len(tensor_list),) + first_label.shape

    # Create memory-mapped arrays (writes directly to disk)
    mmap_input = np.lib.format.open_memmap(
        file_path + "_input.npy", mode='w+', dtype=np.float32, shape=input_shape
    )
    mmap_labels = np.lib.format.open_memmap(
        file_path + "_labels.npy", mode='w+', dtype=np.float32, shape=label_shape
    )

    # Process in batches: stack on GPU, move to CPU once, write to mmap
    # Balance between speed (larger batches) and memory (smaller batches)
    batch_size = 500  # Process 500 tensors at a time (~850MB CPU RAM peak)

    for i in range(0, len(tensor_list), batch_size):
        batch_end = min(i + batch_size, len(tensor_list))
        batch_size_actual = batch_end - i

        # Stack batch on GPU (preserves individual tensor shapes), then single transfer to CPU
        # torch.stack creates new dimension, so (1,3,384,384) x 500 -> (500,1,3,384,384)
        batch_inputs = torch.stack([tensor_list[j][0] for j in range(i, batch_end)], dim=0)
        batch_labels = torch.stack([tensor_list[j][1] for j in range(i, batch_end)], dim=0)

        # Single GPU->CPU transfer and numpy conversion for entire batch
        batch_inputs_np = batch_inputs.detach().cpu().numpy()
        batch_labels_np = batch_labels.detach().cpu().numpy()

        # Write batch to memory-mapped file
        mmap_input[i:batch_end] = batch_inputs_np
        mmap_labels[i:batch_end] = batch_labels_np

        # Free memory
        del batch_inputs, batch_labels, batch_inputs_np, batch_labels_np

    # Final flush and cleanup
    mmap_input.flush()
    mmap_labels.flush()
    del mmap_input, mmap_labels
