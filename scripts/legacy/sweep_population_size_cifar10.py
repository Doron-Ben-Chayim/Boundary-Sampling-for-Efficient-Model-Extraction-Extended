#!/usr/bin/env python3
"""
BAM Hyperparameter Sensitivity: Population Size (N) Sweep

Sweeps population_size N ∈ {2000, 5000, 10000, 15000, 20000} on CIFAR-10
with all other BAM parameters fixed. Reports surrogate accuracy, ASR, and
query count for each N. Used to quantify graceful degradation as N shrinks.

Usage:
    python hyperparameter_sweep_population_size.py
"""

import bisect
import gc
import json
import math
import os
import random
import shutil
import sys
import time
import warnings
from collections import OrderedDict
from statistics import mean

import matplotlib
import config as repo_config  # repo-root paths (renamed to avoid collision with BAM Config.instance)
matplotlib.use('Agg')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from art.attacks.evasion import ProjectedGradientDescentPyTorch
from art.estimators.classification import PyTorchClassifier
from torch import optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms

warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =============================================================================
# Constants
# =============================================================================

BASE_DIR = str(repo_config.RESULTS_ROOT / 'gradient_obfuscation')
NUM_CLASSES = 10
IMAGE_SIZE = 32
CIFAR_MEAN = [0.5, 0.5, 0.5]
CIFAR_STD  = [0.5, 0.5, 0.5]
BAM_DATA_DIR = str(repo_config.GENERATIONS_ROOT)
SURROGATE_SAVE_DIR = os.path.join(BASE_DIR, 'saved_surrogates_pop_sweep')
DATA_ROOT = str(repo_config.DATA_ROOT)

# Fixed BAM parameters
BAM_K_RATIO = 0.3        # k = 30% of N
BAM_GENERATIONS = 30
BAM_EPSILON = 0.0005
BAM_SPREAD = 10
SURROGATE_EPOCHS = 20
SURROGATE_BATCH_SIZE = 64

# Sweep values
POPULATION_VALUES = [2000, 5000, 10000, 15000, 20000]

CIFAR_MEAN_T = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
CIFAR_STD_T  = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)

for d in [BAM_DATA_DIR, SURROGATE_SAVE_DIR]:
    os.makedirs(d, exist_ok=True)

print("Running BAM hyperparameter sweep: population size (N)")

# =============================================================================
# Config Singleton
# =============================================================================

class Config:
    instance = None

    @classmethod
    def init(cls, population_size, k):
        cls.instance = {
            'k': k,
            'epsilon': BAM_EPSILON,
            'population_size': population_size,
            'generations': BAM_GENERATIONS,
            'search_spread': BAM_SPREAD,
            'epochs': SURROGATE_EPOCHS,
            'dont_get_from_dist': True,
            'num_of_classes': NUM_CLASSES,
            'optimizer_name': 'AdamW',
            'batch_size': SURROGATE_BATCH_SIZE,
            'delete_checkpoints': True,
            'genetic_alg_prediction_max_batch_size': 500,
            'data_directory': BAM_DATA_DIR,
            'destination_folder': '{data_directory}/{model_class}/{generations}_generations',
            'file_path_confidence_batch': '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy',
        }

# Initialize with default (will be re-initialized per sweep step)
Config.init(POPULATION_VALUES[-1], int(POPULATION_VALUES[-1] * BAM_K_RATIO))

# =============================================================================
# Normalization
# =============================================================================

def normalize_for_model(img):
    img = torch.clamp(img, 0, 1)
    return (img - CIFAR_MEAN_T.to(img.device)) / CIFAR_STD_T.to(img.device)

def denormalize_from_model(img):
    denorm = img * CIFAR_STD_T.to(img.device) + CIFAR_MEAN_T.to(img.device)
    return torch.clamp(denorm, 0, 1)

# =============================================================================
# CIFAR-10 Models (identical to posthoc sweep)
# =============================================================================

class AlexnetCIFAR10(nn.Module):
    def __init__(self, name="victim_cifar10"):
        super().__init__()
        self.name = name
        self.num_classes = 10
        self.conv1 = nn.Conv2d(3, 48, 5, stride=1, padding=2)
        self.conv1.bias.data.normal_(0, 0.01); self.conv1.bias.data.fill_(0)
        self.relu = nn.ReLU()
        self.lrn = nn.LocalResponseNorm(2)
        self.pad = nn.MaxPool2d(3, stride=2)
        self.bn1 = nn.BatchNorm2d(48, eps=0.001)
        self.conv2 = nn.Conv2d(48, 128, 5, stride=1, padding=2)
        self.conv2.bias.data.normal_(0, 0.01); self.conv2.bias.data.fill_(1.0)
        self.bn2 = nn.BatchNorm2d(128, eps=0.001)
        self.conv3 = nn.Conv2d(128, 192, 3, stride=1, padding=1)
        self.conv3.bias.data.normal_(0, 0.01); self.conv3.bias.data.fill_(0)
        self.bn3 = nn.BatchNorm2d(192, eps=0.001)
        self.conv4 = nn.Conv2d(192, 192, 3, stride=1, padding=1)
        self.conv4.bias.data.normal_(0, 0.01); self.conv4.bias.data.fill_(1.0)
        self.bn4 = nn.BatchNorm2d(192, eps=0.001)
        self.conv5 = nn.Conv2d(192, 128, 3, stride=1, padding=1)
        self.conv5.bias.data.normal_(0, 0.01); self.conv5.bias.data.fill_(1.0)
        self.bn5 = nn.BatchNorm2d(128, eps=0.001)
        self.fc1 = nn.Linear(1152, 512)
        self.fc1.bias.data.normal_(0, 0.01); self.fc1.bias.data.fill_(0)
        self.drop = nn.Dropout(p=0.5)
        self.bn6 = nn.BatchNorm1d(512, eps=0.001)
        self.fc2 = nn.Linear(512, 256)
        self.fc2.bias.data.normal_(0, 0.01); self.fc2.bias.data.fill_(0)
        self.bn7 = nn.BatchNorm1d(256, eps=0.001)
        self.fc3 = nn.Linear(256, 10)
        self.fc3.bias.data.normal_(0, 0.01); self.fc3.bias.data.fill_(0)

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        testset = datasets.CIFAR10(root=DATA_ROOT, train=False, download=False, transform=transform)
        self.testloader = DataLoader(testset, batch_size=512, shuffle=False)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(device)
        x = self.bn1(self.pad(self.lrn(self.relu(self.conv1(x)))))
        x = self.bn2(self.pad(self.lrn(self.relu(self.conv2(x)))))
        x = self.bn3(self.relu(self.conv3(x)))
        x = self.bn4(self.relu(self.conv4(x)))
        x = self.bn5(self.pad(self.relu(self.conv5(x))))
        x = x.view(-1, 128 * 3 * 3)
        x = self.bn6(self.drop(self.relu(self.fc1(x))))
        x = self.bn7(self.drop(self.relu(self.fc2(x))))
        return self.fc3(x)

    def test_model(self):
        self.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(device), labels.to(device)
                _, predicted = torch.max(self(images), 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"Victim accuracy: {100 * acc:.2f}%")
        return acc


class AlexnetSurrogateCIFAR10(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 48, kernel_size=5, stride=1, padding=2)
        self.conv1.bias.data.normal_(0, 0.01); self.conv1.bias.data.fill_(0)
        self.relu = nn.ReLU()
        self.lrn = nn.LocalResponseNorm(2)
        self.pad = nn.MaxPool2d(3, stride=2)
        self.bn1 = nn.BatchNorm2d(48, eps=0.001)
        self.layer1 = self._res_block(48, 128, 1)
        self.layer2 = self._res_block(128, 192, 2)
        self.layer3 = self._res_block(192, 192, 1)
        self.layer4 = self._res_block(192, 128, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(128, 512)
        self.drop = nn.Dropout(p=0.5)
        self.bn2 = nn.BatchNorm1d(512, eps=0.001)
        self.fc2 = nn.Linear(512, 256)
        self.bn3 = nn.BatchNorm1d(256, eps=0.001)
        self.fc3 = nn.Linear(256, num_classes)

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        testset = datasets.CIFAR10(root=DATA_ROOT, train=False, download=False, transform=transform)
        self.testloader = DataLoader(testset, batch_size=1024, shuffle=False)
        self.test_accuracy_list = []

    def _res_block(self, ic, oc, stride):
        return nn.Sequential(
            nn.Conv2d(ic, oc, 3, stride=stride, padding=1),
            nn.BatchNorm2d(oc), nn.ReLU(inplace=True),
            nn.Conv2d(oc, oc, 3, stride=1, padding=1),
            nn.BatchNorm2d(oc), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.pad(self.lrn(self.relu(self.conv1(x))))
        x = self.bn1(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = self.avg_pool(x).view(x.size(0), -1)
        x = self.bn2(self.drop(self.fc1(x)))
        x = self.bn3(self.fc2(x))
        return self.fc3(x)

    def validate_model(self):
        correct = total = 0
        model = nn.DataParallel(self).to(device) if torch.cuda.is_available() else self
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(device), labels.to(device)
                _, predicted = torch.max(model(images), 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"Accuracy on test set is: {100 * acc:.2f}%")
        self.test_accuracy_list.append(acc)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc

    def test_model(self):
        correct = total = 0
        model = nn.DataParallel(self).to(device) if torch.cuda.is_available() else self
        with torch.no_grad():
            for images, labels in self.testloader:
                images = images.view(images.shape[0], 3, 32, 32).detach().clone()
                outputs = model(images)
                images, labels, outputs = images.to(device), labels.to(device), outputs.to(device)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"Surrogate accuracy: {100 * acc:.2f}%")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc

    def train_model(self, train_loader, criterion, optimizer, n_epochs=20, print_every=500,
                    model_name="pop_sweep_surrogate"):
        if torch.cuda.is_available():
            model = nn.DataParallel(self).to(device)
        else:
            model = self

        best_acc = 0.0
        best_state = None
        patience_counter = 0

        for epoch in range(n_epochs):
            self.train()
            running_loss = correct = total = 0
            start = time.time()
            start_epoch = time.time()

            for i, (inputs, labels) in enumerate(train_loader):
                inputs = inputs.view(inputs.shape[0], 3, 32, 32).detach().clone()
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                try:
                    labels = labels.view(-1, outputs.size()[1]).float().detach().clone().requires_grad_(True)
                except:
                    labels = torch.tensor(list(
                        map(lambda x: [1.0 if j == x else 0.0 for j in range(NUM_CLASSES)], labels)
                    )).detach().clone().requires_grad_(True)
                outputs, labels = outputs.to(device), labels.to(device)
                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                _, labels_max = torch.max(labels.data, 1)
                correct += (predicted == labels_max).sum().item()

                if i % print_every == print_every - 1:
                    print('[%d, %5d] loss: %.3f accuracy: %.3f time: %.3fs' % (
                        epoch + 1, i + 1, running_loss / print_every, 100 * correct / total,
                        time.time() - start))
                    running_loss = correct = total = 0
                    start = time.time()

            print(f'Epoch {epoch + 1} took {time.time() - start_epoch:.1f}s')
            val_acc = self.validate_model()
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
            print(f"Saved model checkpoint!")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if patience_counter >= 3:
                print(f"  Early stopping at epoch {epoch+1} (no improvement for 3 epochs)")
                break

        if best_state is not None:
            self.load_state_dict(best_state)
        print(f"Max accuracy: {max(self.test_accuracy_list):.4f}")


# =============================================================================
# Data Generation & Helpers
# =============================================================================

def generate_random_data_cifar10(num_images):
    image_size = (1, 3, 32, 32)
    return [torch.rand(image_size).cpu() for _ in range(num_images)]


def save_tensor_list_to_file(tensor_list, file_path):
    tensor_array_input  = [x[0].detach().cpu().numpy() for x in tensor_list]
    tensor_array_labels = [x[1].detach().cpu().numpy() for x in tensor_list]
    np.save(file_path + "_input",  tensor_array_input)
    np.save(file_path + "_labels", tensor_array_labels)


class MmapDataset(Dataset):
    """Memory-mapped dataset loader."""
    def __init__(self, data_dir):
        file_list = os.listdir(data_dir)
        input_files  = sorted([x for x in file_list if "_input" in x])
        label_files  = sorted([x for x in file_list if "_labels" in x])
        self.cumulative_sizes = [0]
        self._mmap_data   = OrderedDict()
        self._mmap_labels = OrderedDict()
        self._max_open = 256
        self.input_files = [os.path.join(data_dir, f) for f in input_files]
        self.label_files = [os.path.join(data_dir, f) for f in label_files]
        for fname in self.input_files:
            arr = np.load(fname, mmap_mode='r')
            self.cumulative_sizes.append(self.cumulative_sizes[-1] + arr.shape[0])
        self.total_samples = self.cumulative_sizes[-1]
        print(f"  Loaded {self.total_samples} samples from {len(input_files)} files (mmap)")

    def __len__(self):
        return self.total_samples

    def _get_mmap(self, file_idx):
        if file_idx in self._mmap_data:
            self._mmap_data.move_to_end(file_idx)
            self._mmap_labels.move_to_end(file_idx)
            return self._mmap_data[file_idx], self._mmap_labels[file_idx]
        if len(self._mmap_data) >= self._max_open:
            oldest = next(iter(self._mmap_data))
            del self._mmap_data[oldest], self._mmap_labels[oldest]
        d = np.load(self.input_files[file_idx],  mmap_mode='r')
        l = np.load(self.label_files[file_idx], mmap_mode='r')
        self._mmap_data[file_idx]   = d
        self._mmap_labels[file_idx] = l
        return d, l

    def __getitem__(self, idx):
        file_idx   = bisect.bisect_right(self.cumulative_sizes, idx) - 1
        sample_idx = idx - self.cumulative_sizes[file_idx]
        d, l = self._get_mmap(file_idx)
        data   = np.squeeze(d[sample_idx]).copy().astype(np.float32)
        labels = np.squeeze(l[sample_idx]).copy().astype(np.float32)
        return torch.from_numpy(data), torch.from_numpy(labels)


# =============================================================================
# ASR Evaluation
# =============================================================================

def get_correct_loader(model, data_loader):
    model.eval()
    correct_images, correct_labels = [], []
    input_shape = None
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if input_shape is None:
                input_shape = tuple(inputs.shape[1:])
            _, predicted = torch.max(model(inputs), 1)
            mask = predicted == labels
            correct_images.append(inputs[mask])
            correct_labels.append(labels[mask])
    correct_images = torch.cat(correct_images, dim=0)
    correct_labels = torch.cat(correct_labels, dim=0)
    ds = TensorDataset(correct_images, correct_labels)
    return DataLoader(ds, batch_size=data_loader.batch_size, shuffle=False), input_shape


def evaluate_asr(surrogate_model, victim_model, num_classes, data_loader):
    new_loader, input_shape = get_correct_loader(surrogate_model, data_loader)
    loss_fn = nn.CrossEntropyLoss()
    total_fooled = 0
    for images, labels in new_loader:
        clf = PyTorchClassifier(model=surrogate_model, loss=loss_fn,
                                input_shape=input_shape, nb_classes=num_classes)
        pgd = ProjectedGradientDescentPyTorch(estimator=clf, max_iter=random.randint(10, 20),
                                              eps=30/255, num_random_init=1)
        x_adv = torch.from_numpy(pgd.generate(x=images.cpu().numpy())).to(device)
        victim_model.eval()
        adv_preds = victim_model(x_adv).argmax(dim=1)
        total_fooled += (labels.to(device) != adv_preds).sum().item()
    return total_fooled / len(new_loader.sampler)


# =============================================================================
# BAM Extractor (no post-hoc smoothing, vanilla BAM)
# =============================================================================

class BAMExtractor:
    """Standard BAM genetic algorithm — no defense applied."""

    def __init__(self, model, data_generator_fn, num_classes, model_name):
        self.device = device
        self.model = model.to(self.device)
        if torch.cuda.is_available():
            self.model = nn.DataParallel(self.model)
        self.query_counter = 0
        self.avg_fitness = []
        self.data_generator_fn = data_generator_fn
        self.num_classes = num_classes
        self.model_name = model_name

    def fitness(self, population, epsilon):
        predictions_tensor = torch.cat([ind[1] for ind in population])
        max_probs, _ = torch.max(predictions_tensor, dim=1)
        boundary_fitness = torch.clamp(max_probs - epsilon, min=0.0)
        return [x.item() for x in torch.split(boundary_fitness, 1, dim=0)]

    def generate_population(self, size, generations):
        random_data = self.data_generator_fn(size)
        return self._query_and_save(random_data, 0, generations)

    def select(self, population, fitnesses, k):
        indexed = sorted(enumerate(fitnesses), key=lambda x: x[1])
        return [population[i] for i, _ in indexed[:k]]

    def mutate(self, top_k_pop, full_pop, target_size, search_spread):
        new_pop = [x[0][0] for x in top_k_pop]
        max_v, _ = torch.max(torch.stack([x[0][0] for x in full_pop]), dim=0)
        min_v, _ = torch.min(torch.stack([x[0][0] for x in full_pop]), dim=0)
        ss = ((max_v - min_v) / search_spread).detach()
        pop_tensor = torch.cat(new_pop)
        shape = tuple(pop_tensor.shape)
        factor = math.ceil(target_size / len(new_pop))
        offspring = []
        for _ in range(factor - 1):
            sign = random.choice([1, -1])
            offspring.append(sign * (2 * ss * torch.rand(shape) - ss) + pop_tensor)
        flat = [item for sublist in [list(torch.split(x, 1, dim=0)) for x in offspring] for item in sublist]
        combined = flat + new_pop
        return random.sample(combined, target_size)

    def _query_and_save(self, population, cur_gen, generations):
        max_batch = Config.instance["genetic_alg_prediction_max_batch_size"]
        cur_dataset = []
        save_dataset = []
        with torch.inference_mode():
            for i in range(0, len(population), max_batch):
                batch = torch.cat(population[i:i + max_batch], dim=0).to(self.device)
                logits = self.model(batch).float()
                probs = F.softmax(logits, dim=1)
                for j in range(probs.shape[0]):
                    cur_dataset.append((population[i + j].cpu(), probs[j:j+1].cpu()))
                    save_dataset.append((population[i + j].cpu(), logits[j:j+1].cpu()))
                self.query_counter += batch.shape[0]
                del batch, logits, probs
        gc.collect()
        torch.cuda.empty_cache()

        data_dir = Config.instance["data_directory"]
        dest = f"{data_dir}/{self.model_name}/{generations}_generations"
        os.makedirs(dest, exist_ok=True)
        fpath = f"{dest}/Toward_proxy_dataset_confidence_{generations}_batch_{cur_gen}"
        save_tensor_list_to_file(save_dataset, fpath)
        return cur_dataset

    def run(self, generations, k, epsilon, population_size, search_spread):
        population = self.generate_population(population_size, generations)
        for gen in range(generations):
            t0 = time.time()
            fitnesses = self.fitness(population, epsilon)
            top_k = self.select(population, fitnesses, k)
            top_k_with_fit = [(ind, f) for ind, f in zip(top_k, sorted(fitnesses)[:k])]
            new_pop = self.mutate(top_k_with_fit, population, population_size, search_spread)
            population = self._query_and_save(new_pop, gen, generations)
            preds = torch.cat([ind[1] for ind in population])
            avg_max = preds.max(dim=1)[0].mean().item()
            self.avg_fitness.append(avg_max)
            elapsed = time.time() - t0
            print(f"  Gen {gen+1}/{generations} | avg_max_prob={avg_max:.4f} | "
                  f"queries={self.query_counter} | time={elapsed:.1f}s")


# =============================================================================
# Victim Training
# =============================================================================

def train_victim_cifar10(model, trainloader, epochs=50):
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        running_loss = correct = total = 0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(trainloader):.4f} "
                  f"Acc: {100*correct/total:.2f}%")
    return model


# =============================================================================
# Main Sweep
# =============================================================================

def main():
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(BASE_DIR, f"results_pop_sweep_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    json_path = os.path.join(results_dir, "sweep_results.json")
    print(f"Results will be saved to: {results_dir}")

    results = {
        "sweep_type": "population_size",
        "dataset": "cifar10",
        "description": "Population size N sweep with fixed k/N=0.3, search_spread=10, generations=30.",
        "parameter_name": "population_size",
        "parameter_values": [],
        "k_values": [],
        "victim_accuracy": [],
        "surrogate_accuracy": [],
        "attack_success_rate": [],
        "num_queries": [],
        "fixed_params": {
            "k_ratio": BAM_K_RATIO,
            "generations": BAM_GENERATIONS,
            "epsilon": BAM_EPSILON,
            "search_spread": BAM_SPREAD,
            "surrogate_epochs": SURROGATE_EPOCHS,
        },
    }

    # Step 1: Train victim ONCE
    print("\n" + "="*80)
    print("TRAINING VICTIM (once)")
    print("="*80)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    trainset = datasets.CIFAR10(root=DATA_ROOT, train=True, download=False, transform=transform)
    trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=4)
    victim = AlexnetCIFAR10(name="victim_pop_sweep")
    victim = train_victim_cifar10(victim, trainloader, epochs=50)
    victim.eval()
    victim_acc_baseline = victim.test_model()
    results["victim_accuracy_baseline"] = victim_acc_baseline * 100

    victim_state = {k: v.cpu().clone() for k, v in victim.state_dict().items()}

    # Step 2: Sweep population sizes
    skip_values = set()
    if '--skip' in sys.argv:
        idx = sys.argv.index('--skip')
        for v in sys.argv[idx+1:]:
            try:
                skip_values.add(int(v))
            except ValueError:
                break
        print(f"Skipping already-completed N values: {sorted(skip_values)}")

    for pop_size in POPULATION_VALUES:
        if pop_size in skip_values:
            print(f"\n  Skipping N={pop_size} (already completed)")
            continue
        k = int(pop_size * BAM_K_RATIO)
        Config.init(pop_size, k)
        config = Config.instance

        print("\n" + "="*80)
        print(f"POPULATION SIZE N={pop_size}, k={k}")
        print("="*80)

        bam_dir = os.path.join(BAM_DATA_DIR, f"pop_sweep_N{pop_size}_AlexnetSurrogate")
        if os.path.exists(bam_dir):
            shutil.rmtree(bam_dir)

        # Reload victim
        victim_run = AlexnetCIFAR10(name=f"victim_N{pop_size}")
        victim_run.load_state_dict(victim_state)
        victim_run.to(device)
        victim_run.eval()
        victim_acc = victim_acc_baseline

        # Update config data directory
        Config.instance['data_directory'] = bam_dir
        Config.instance['destination_folder'] = '{data_directory}/AlexnetSurrogateCIFAR10/{generations}_generations'
        Config.instance['file_path_confidence_batch'] = '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy'

        # Run BAM
        print(f"\n[Step 1] Running BAM with N={pop_size}, k={k}...")
        victim_run.train()
        extractor = BAMExtractor(
            model=victim_run,
            data_generator_fn=generate_random_data_cifar10,
            num_classes=NUM_CLASSES,
            model_name="AlexnetSurrogateCIFAR10",
        )
        extractor.run(
            generations=config["generations"],
            k=config["k"],
            epsilon=config["epsilon"],
            population_size=config["population_size"],
            search_spread=config["search_spread"],
        )
        num_queries = extractor.query_counter
        print(f"Total queries: {num_queries}")

        del extractor, victim_run
        gc.collect()
        torch.cuda.empty_cache()

        # Train surrogate
        print(f"\n[Step 2] Training surrogate (N={pop_size})...")
        dest = os.path.join(bam_dir, "AlexnetSurrogateCIFAR10",
                            f"{config['generations']}_generations")
        dataset = MmapDataset(dest)
        dataloader = DataLoader(dataset, batch_size=config["batch_size"],
                                shuffle=True, num_workers=2, pin_memory=True)
        surrogate = AlexnetSurrogateCIFAR10()
        surrogate.to(device)
        criterion = nn.MSELoss().to(device)
        optimizer = optim.AdamW(surrogate.parameters(), lr=5e-3)
        surrogate.train_model(dataloader, criterion, optimizer, n_epochs=config["epochs"])
        surrogate_acc = surrogate.test_model()

        if hasattr(dataset, '_mmap_data'):
            dataset._mmap_data.clear(); dataset._mmap_labels.clear()
        del dataloader, dataset
        gc.collect()
        torch.cuda.empty_cache()

        # ASR evaluation
        print(f"\n[Step 3] Evaluating ASR (N={pop_size})...")
        victim_asr = AlexnetCIFAR10(name="victim_asr")
        victim_asr.load_state_dict(victim_state)
        victim_asr.to(device)
        victim_asr.eval()

        asr = evaluate_asr(surrogate, victim_asr, NUM_CLASSES, surrogate.testloader)
        print(f"ASR (PGD transfer): {asr*100:.2f}%")

        del surrogate, victim_asr
        gc.collect()
        torch.cuda.empty_cache()

        # Record
        results["parameter_values"].append(pop_size)
        results["k_values"].append(k)
        results["victim_accuracy"].append(victim_acc * 100)
        results["surrogate_accuracy"].append(surrogate_acc * 100)
        results["attack_success_rate"].append(asr * 100)
        results["num_queries"].append(num_queries)

        print(f"\n  >> N={pop_size} | k={k} | Victim: {victim_acc*100:.2f}% | "
              f"Surrogate: {surrogate_acc*100:.2f}% | ASR: {asr*100:.2f}% | Queries: {num_queries}")

        # Incremental save
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Results saved to {json_path}")

        # Clean up BAM data
        if os.path.isdir(bam_dir):
            shutil.rmtree(bam_dir)
            print(f"  Cleaned up BAM data: {bam_dir}")

    # Final summary
    print("\n" + "="*80)
    print("POPULATION SIZE SWEEP COMPLETE")
    print("="*80)
    print(f"{'N':<10} {'k':<8} {'Victim Acc':<14} {'Surrogate Acc':<16} {'ASR':<10} {'Queries':<10}")
    print("-"*70)
    for i, n in enumerate(results["parameter_values"]):
        print(f"{n:<10} {results['k_values'][i]:<8} {results['victim_accuracy'][i]:<14.2f} "
              f"{results['surrogate_accuracy'][i]:<16.2f} "
              f"{results['attack_success_rate'][i]:<10.2f} "
              f"{results['num_queries'][i]:<10}")

    print(f"\nFull results: {json_path}")


if __name__ == "__main__":
    main()
