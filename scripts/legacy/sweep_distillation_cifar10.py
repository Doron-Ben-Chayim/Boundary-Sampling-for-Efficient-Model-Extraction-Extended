#!/usr/bin/env python3
"""
Defensive Distillation Parameter Sweep for BAM Robustness

Sweeps through multiple temperature values to show that BAM extraction and victim model
performance collapse together as defense strength increases.

Temperature values: [1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
"""

import argparse
import gc
import json
import logging
import math
import os
import pickle
import random
import shutil
import sys
import time
import warnings
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
from art.attacks.evasion import ProjectedGradientDescentPyTorch
from art.estimators.classification import PyTorchClassifier
from torch import optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms
import config as repo_config  # repo-root paths (renamed to avoid collision with BAM Config.instance)
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Path constants ──
CIFAR10_ROOT = str(repo_config.DATA_ROOT)
BAM_DATA_DIR = str(repo_config.GENERATIONS_ROOT)
BASE_DIR = str(repo_config.RESULTS_ROOT / 'gradient_obfuscation')
VICTIM_SAVE_DIR = os.path.join(BASE_DIR, 'saved_victims')
SURROGATE_SAVE_DIR = os.path.join(BASE_DIR, 'saved_surrogates')

for d in [BAM_DATA_DIR, VICTIM_SAVE_DIR, SURROGATE_SAVE_DIR]:
    os.makedirs(d, exist_ok=True)


# =============================================================================
# 2. Model Architectures (from gradient_obfuscation_robustness.py)
# =============================================================================

class Alexnet(nn.Module):
    def __init__(self, name="victim_model", n_outputs=10):
        super(Alexnet, self).__init__()
        self.name = name
        self.num_classes = n_outputs
        self.conv1 = nn.Conv2d(3, 48, 5, stride=1, padding=2)
        self.conv1.bias.data.normal_(0, 0.01)
        self.conv1.bias.data.fill_(0)
        self.relu = nn.ReLU()
        self.lrn = nn.LocalResponseNorm(2)
        self.pad = nn.MaxPool2d(3, stride=2)
        self.batch_norm1 = nn.BatchNorm2d(48, eps=0.001)
        self.conv2 = nn.Conv2d(48, 128, 5, stride=1, padding=2)
        self.conv2.bias.data.normal_(0, 0.01)
        self.conv2.bias.data.fill_(1.0)
        self.batch_norm2 = nn.BatchNorm2d(128, eps=0.001)
        self.conv3 = nn.Conv2d(128, 192, 3, stride=1, padding=1)
        self.conv3.bias.data.normal_(0, 0.01)
        self.conv3.bias.data.fill_(0)
        self.batch_norm3 = nn.BatchNorm2d(192, eps=0.001)
        self.conv4 = nn.Conv2d(192, 192, 3, stride=1, padding=1)
        self.conv4.bias.data.normal_(0, 0.01)
        self.conv4.bias.data.fill_(1.0)
        self.batch_norm4 = nn.BatchNorm2d(192, eps=0.001)
        self.conv5 = nn.Conv2d(192, 128, 3, stride=1, padding=1)
        self.conv5.bias.data.normal_(0, 0.01)
        self.conv5.bias.data.fill_(1.0)
        self.batch_norm5 = nn.BatchNorm2d(128, eps=0.001)
        self.fc1 = nn.Linear(1152, 512)
        self.fc1.bias.data.normal_(0, 0.01)
        self.fc1.bias.data.fill_(0)
        self.drop = nn.Dropout(p=0.5)
        self.batch_norm6 = nn.BatchNorm1d(512, eps=0.001)
        self.fc2 = nn.Linear(512, 256)
        self.fc2.bias.data.normal_(0, 0.01)
        self.fc2.bias.data.fill_(0)
        self.batch_norm7 = nn.BatchNorm1d(256, eps=0.001)
        self.fc3 = nn.Linear(256, 10)
        self.fc3.bias.data.normal_(0, 0.01)
        self.fc3.bias.data.fill_(0)
        self.soft = nn.Softmax(dim=1)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_accuracy_list = []
        transform = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        testset = datasets.CIFAR10(root=CIFAR10_ROOT, train=False, download=False, transform=transform)
        self.testloader = DataLoader(testset, batch_size=512, shuffle=False)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(self.device)
        layer1 = self.batch_norm1(self.pad(self.lrn(self.relu(self.conv1(x)))))
        layer2 = self.batch_norm2(self.pad(self.lrn(self.relu(self.conv2(layer1)))))
        layer3 = self.batch_norm3(self.relu(self.conv3(layer2)))
        layer4 = self.batch_norm4(self.relu(self.conv4(layer3)))
        layer5 = self.batch_norm5(self.pad(self.relu(self.conv5(layer4))))
        flatten = layer5.view(-1, 128 * 3 * 3)
        fully1 = self.relu(self.fc1(flatten))
        fully1 = self.batch_norm6(self.drop(fully1))
        fully2 = self.relu(self.fc2(fully1))
        fully2 = self.batch_norm7(self.drop(fully2))
        logits = self.fc3(fully2)
        return logits

    def test_model(self):
        correct = 0
        total = 0
        model = None
        if torch.cuda.is_available():
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            model = nn.DataParallel(self, device_ids=gpu_list).to(self.device)
        with torch.no_grad():
            for images, labels in self.testloader:
                images = images.view(images.shape[0], 3, 32, 32).detach().clone()
                if torch.cuda.is_available():
                    outputs = model(images)
                else:
                    outputs = self(images)
                images, labels, outputs = images.to(self.device), labels.to(self.device), outputs.to(self.device)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = 100 * correct / total
        print(f"The accuracy of the victim model f is: {acc}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return correct / total


class AlexnetSurrogate(nn.Module):
    def __init__(self, num_classes=10):
        super(AlexnetSurrogate, self).__init__()
        self.conv1 = nn.Conv2d(3, 48, kernel_size=5, stride=1, padding=2)
        self.conv1.bias.data.normal_(0, 0.01)
        self.conv1.bias.data.fill_(0)
        self.relu = nn.ReLU()
        self.lrn = nn.LocalResponseNorm(2)
        self.pad = nn.MaxPool2d(3, stride=2)
        self.batch_norm1 = nn.BatchNorm2d(48, eps=0.001)
        self.layer1 = self.make_residue_block(48, 128, stride=1)
        self.layer2 = self.make_residue_block(128, 192, stride=2)
        self.layer3 = self.make_residue_block(192, 192, stride=1)
        self.layer4 = self.make_residue_block(192, 128, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(128, 512)
        self.fc1.bias.data.normal_(0, 0.01)
        self.fc1.bias.data.fill_(0)
        self.drop = nn.Dropout(p=0.5)
        self.batch_norm2 = nn.BatchNorm1d(512, eps=0.001)
        self.fc2 = nn.Linear(512, 256)
        self.fc2.bias.data.normal_(0, 0.01)
        self.fc2.bias.data.fill_(0)
        self.batch_norm3 = nn.BatchNorm1d(256, eps=0.001)
        self.fc3 = nn.Linear(256, num_classes)
        self.fc3.bias.data.normal_(0, 0.01)
        self.fc3.bias.data.fill_(0)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_accuracy_list = []
        transform = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        testset = datasets.CIFAR10(root=CIFAR10_ROOT, train=False, download=False, transform=transform)
        self.testloader = DataLoader(testset, batch_size=1024, shuffle=False)

    def make_residue_block(self, in_channels, out_channels, stride):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.lrn(x)
        x = self.pad(x)
        x = self.batch_norm1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.drop(x)
        x = self.batch_norm2(x)
        x = self.fc2(x)
        x = self.batch_norm3(x)
        x = self.fc3(x)
        return x

    def train_model(self, train_loader, criterion, optimizer, n_epochs=10, print_every=500,
                    model_name="Alexnet_surrogate_model"):
        model, best_val_accuracy, best_model_state_dict, start_epoch = prepare_for_training(self, model_name, optimizer)
        for epoch in range(start_epoch, n_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()
            start_time_epoch = time.time()
            for i, (inputs, labels) in enumerate(train_loader, 0):
                inputs = inputs.view(inputs.shape[0], 3, 32, 32).detach().clone()
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                if torch.cuda.is_available():
                    outputs = model(inputs)
                else:
                    outputs = self(inputs)
                try:
                    labels = labels.view(-1, outputs.size()[1]).float().detach().clone().requires_grad_(True)
                except:
                    labels = torch.tensor(list(
                        map(lambda x: one_hot_encode(x, outputs.size()[1]), labels))).detach().clone().requires_grad_(True)
                outputs, labels = outputs.to(self.device), labels.to(self.device)
                loss = criterion(outputs, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                _, labels = torch.max(labels.data, 1)
                correct += (predicted == labels).sum().item()
                if i % print_every == print_every - 1:
                    finish_time = time.time()
                    total_time = finish_time - start_time
                    print('[%d, %5d] loss: %.3f accuracy: %.3f time: %.3fs' % (
                        epoch + 1, i + 1, running_loss / print_every, 100 * correct / total, total_time))
                    running_loss = 0.0
                    correct = 0
                    total = 0
                    start_time = time.time()
            finish_time_epoch = time.time()
            print(f'Epoch {epoch + 1} took {finish_time_epoch - start_time_epoch:.1f}s')
            validation_accuracy = self.validate_model()
            self.test_accuracy_list.append(validation_accuracy)
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': self.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_accuracy_list': self.test_accuracy_list
            }
            directory = os.path.join(SURROGATE_SAVE_DIR, 'checkpoints', self.__class__.__name__)
            os.makedirs(directory, exist_ok=True)
            torch.save(checkpoint, os.path.join(directory, f'{model_name}.pth'))
            if validation_accuracy > best_val_accuracy:
                best_val_accuracy = validation_accuracy
                best_model_state_dict = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'test_accuracy_list': self.test_accuracy_list
                }
                torch.save(best_model_state_dict, os.path.join(directory, f'best_accuracy_{model_name}.pth'))
            print("Saved model checkpoint!")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"Max accuracy: {max(self.test_accuracy_list)} at epoch {self.test_accuracy_list.index(max(self.test_accuracy_list))}")

    def validate_model(self):
        correct = 0
        total = 0
        model = None
        if torch.cuda.is_available():
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            model = nn.DataParallel(self, device_ids=gpu_list).to(self.device)
        with torch.no_grad():
            for images, labels in self.testloader:
                images = images.view(images.shape[0], 3, 32, 32).detach().clone()
                if torch.cuda.is_available():
                    outputs = model(images)
                else:
                    outputs = self(images)
                images, labels, outputs = images.to(self.device), labels.to(self.device), outputs.to(self.device)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f"Accuracy on test set is: {100 * correct / total}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return correct / total

    def test_model(self):
        correct = 0
        total = 0
        model = None
        if torch.cuda.is_available():
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            model = nn.DataParallel(self, device_ids=gpu_list).to(self.device)
        with torch.no_grad():
            for images, labels in self.testloader:
                images = images.view(images.shape[0], 3, 32, 32).detach().clone()
                if torch.cuda.is_available():
                    outputs = model(images)
                else:
                    outputs = self(images)
                images, labels, outputs = images.to(self.device), labels.to(self.device), outputs.to(self.device)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f"The accuracy of the substitute (stolen) model f' is: {100 * correct / total}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return correct / total


# =============================================================================
# 3. Helper Functions
# =============================================================================

def generate_random_data_cifar_old(num_images):
    image_size = (1, 3, 32, 32)
    data = [torch.rand(image_size).cpu() for _ in range(num_images)]
    return data


def save_tensor_list_to_file(tensor_list, file_path):
    tensor_array_input = [x[0].detach().cpu().numpy() for x in tensor_list]
    tensor_array_labels = [x[1].detach().cpu().numpy() if type(x[1]) is not np.int64 else np.array(x[1]) for x in tensor_list]
    np.save(file_path + f"_input", tensor_array_input)
    np.save(file_path + f"_labels", tensor_array_labels)


def one_hot_encode(x, num_classes):
    vec = [0.0] * num_classes
    vec[x] = 1.0
    return vec


def prepare_for_training(self_model, model_name, optimizer):
    start_epoch = 0
    directory = os.path.join(SURROGATE_SAVE_DIR, 'checkpoints', self_model.__class__.__name__)
    if Config.instance["delete_checkpoints"]:
        try:
            shutil.rmtree(directory)
        except OSError:
            pass
    if not os.path.exists(directory):
        os.makedirs(directory)
    if os.path.exists(os.path.join(directory, f'{model_name}.pth')):
        checkpoint = torch.load(os.path.join(directory, f'{model_name}.pth'))
        self_model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        self_model.test_accuracy_list = checkpoint['test_accuracy_list']
        print("Reloaded model checkpoint!")
    else:
        print("Starting from the beginning...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = None
    if torch.cuda.is_available():
        num_of_gpus = torch.cuda.device_count()
        gpu_list = list(range(num_of_gpus))
        model = nn.DataParallel(self_model, device_ids=gpu_list).to(self_model.device)
    if os.path.exists(os.path.join(directory, f'best_accuracy_{model_name}.pth')):
        best_model_state_dict = torch.load(os.path.join(directory, f'best_accuracy_{model_name}.pth'))
        best_val_accuracy = best_model_state_dict['test_accuracy_list'][-1]
    else:
        best_val_accuracy = 0.0
        best_model_state_dict = None
    model.to(self_model.device)
    return model, best_val_accuracy, best_model_state_dict, start_epoch


# =============================================================================
# 4. ASR Evaluation (Transfer Attack)
# =============================================================================

def get_new_data_loader(model, data_loader, device):
    correct_images = []
    correct_labels = []
    input_shape = None
    for inputs, labels in data_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        if input_shape is None:
            input_shape = tuple(inputs.shape[1:])
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        correct_mask = predicted == labels
        correct_images.append(inputs[correct_mask])
        correct_labels.append(labels[correct_mask])
    correct_images = torch.cat(correct_images, dim=0)
    correct_labels = torch.cat(correct_labels, dim=0)
    correct_dataset = TensorDataset(correct_images, correct_labels)
    correct_data_loader = DataLoader(correct_dataset, batch_size=data_loader.batch_size, shuffle=False)
    return correct_data_loader, input_shape


def test_trans(surrogate_model, victim, loss, num_classes, data_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    new_data_loader, input_shape = get_new_data_loader(victim, data_loader, device)
    equality_tensor_p = 0
    loss = nn.CrossEntropyLoss()
    for batch, (images, labels) in enumerate(new_data_loader):
        clf = PyTorchClassifier(model=surrogate_model, loss=loss,
                                input_shape=input_shape, nb_classes=num_classes)
        PGD_attack = ProjectedGradientDescentPyTorch(estimator=clf, max_iter=random.randint(10, 20), eps=30 / 255,
                                                     num_random_init=1)
        victim = victim.to(device)
        x_n = images.cpu().numpy()
        x_p = PGD_attack.generate(x=x_n)
        x_p = torch.from_numpy(x_p).to(device)
        adv_label_p = victim(x_p).argmax(dim=1)
        equality_tensor_p += torch.sum((labels != adv_label_p).int()).item()
    attack_success_rate = equality_tensor_p / len(new_data_loader.sampler)
    return attack_success_rate


# =============================================================================
# 5. Data Loaders for Extracted Data
# =============================================================================

class SmallDatasetLoader(Dataset):
    def __init__(self, data_dir, file_size=20000):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.data_dir = data_dir
        file_list = os.listdir(self.data_dir)
        data_list = sorted([x for x in file_list if "_input" in x])
        labels_list = sorted([x for x in file_list if "_labels" in x])
        self.tensor_list = []
        self.label_list = []
        for data_file_name, labels_file_name in zip(data_list, labels_list):
            data_file_path = os.path.join(self.data_dir, data_file_name)
            labels_file_path = os.path.join(self.data_dir, labels_file_name)
            data = np.load(data_file_path, mmap_mode='r')
            labels = np.load(labels_file_path, mmap_mode='r')
            data = torch.split(torch.tensor(data), split_size_or_sections=1, dim=0)
            labels = list(torch.split(torch.tensor(labels), split_size_or_sections=1, dim=0))
            shape = data[0].shape
            shape_labels = labels[0].shape
            data = [x.view(-1, shape[2], shape[3], shape[4]) for x in data]
            labels = [x.view(-1, shape_labels[2]) for x in labels]
            self.tensor_list.extend(data)
            self.label_list.extend(labels)

    def __len__(self):
        return len(self.tensor_list)

    def add_data(self, cur_tensor_list, cur_label_list):
        self.tensor_list.extend(cur_tensor_list)
        self.label_list.extend(cur_label_list)

    def __getitem__(self, idx):
        return self.tensor_list[idx], self.label_list[idx]


class DatasetLoader(Dataset):
    def __init__(self, data_dir, file_size=20000, transform=None, subset_generations=None):
        self.data_dir = data_dir
        self.transform = transform
        file_list = os.listdir(data_dir)
        self.data_list = sorted([x for x in file_list if "_input" in x])
        self.labels_list = sorted([x for x in file_list if "_labels" in x])
        if subset_generations is not None:
            away_data = sorted([x for x in self.data_list if "Away_" in x], key=lambda y: int(y.split("_")[-2]))
            away_labels = sorted([x for x in self.labels_list if "Away_" in x], key=lambda y: int(y.split("_")[-2]))
            toward_data = sorted([x for x in self.data_list if "Toward_" in x], key=lambda y: int(y.split("_")[-2]))
            toward_labels = sorted([x for x in self.labels_list if "Toward_" in x], key=lambda y: int(y.split("_")[-2]))
            self.data_list = away_data[:subset_generations] + toward_data[:subset_generations]
            self.labels_list = away_labels[:subset_generations] + toward_labels[:subset_generations]
        self.file_size = file_size

    def __len__(self):
        return len(self.data_list) * self.file_size

    def __getitem__(self, idx):
        file_idx = idx // self.file_size
        sample_idx = idx % self.file_size
        data = np.load(os.path.join(self.data_dir, self.data_list[file_idx]), mmap_mode='r')
        labels = np.load(os.path.join(self.data_dir, self.labels_list[file_idx]), mmap_mode='r')
        data = data[sample_idx]
        labels = labels[sample_idx]
        if self.transform:
            data_size = data.shape
            pil_image = torch.tensor(data.squeeze(0)).permute(1, 2, 0).numpy()
            pil_image = self.transform(pil_image)
            pil_image.view(data_size)
            data = pil_image
        return data, labels


# =============================================================================
# 6. BAM: Evolutionary Search + Surrogate Training
# =============================================================================

class BasicModelGeneticAlgorithm:
    def __init__(self, model, random_data_generator_function, num_of_classes, model_name):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        if torch.cuda.is_available():
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            self.model = nn.DataParallel(self.model, device_ids=gpu_list)
        self.query_counter = 0
        self.avg_fitness = []
        self.random_data_generator_function = random_data_generator_function
        self.num_of_classes = num_of_classes
        self.model_name = model_name

    def fitness(self, population, epsilon):
        predictions_tensor = torch.cat([ind[1] - epsilon for ind in population])
        max_probs, _ = torch.max(predictions_tensor, dim=1)
        new_max_probs = torch.max(max_probs, torch.tensor(0))
        return [x.item() for x in torch.split(new_max_probs, split_size_or_sections=1, dim=0)]

    def generate_population(self, size, generations):
        random_data = self.random_data_generator_function(size)
        return self.predict_and_create_proxy_dataset(random_data, 0, generations)

    def select(self, population, fitnesses, k):
        fitnesses_weights = [(i, f) for i, f in enumerate(fitnesses)]
        sorted_fitnesses = sorted(fitnesses_weights, key=lambda x: x[1])
        top_k_fitness = sorted_fitnesses[:k]
        top_k_population = [population[x[0]] for x in top_k_fitness]
        top_k_population_with_fitness = [(population[x[0]], x[1]) for x in top_k_fitness]
        return top_k_population, top_k_population_with_fitness

    def run_genetic_algorithm(self, generations, k, epsilon, population_size, search_spread, non_2d):
        population = self.generate_population(population_size, generations)
        for generation in range(generations):
            gc.collect()
            start_time = time.time()
            fitnesses = self.fitness(population, epsilon)
            fitness_avg = mean(fitnesses)
            self.avg_fitness.append(fitness_avg)
            top_k_population, _ = self.select(population, fitnesses, k)
            gc.collect()
            new_population = self.create_new_generation_with_noise(top_k_population, population, population_size, search_spread)
            gc.collect()
            population = self.predict_and_create_proxy_dataset(new_population, generation, generations)
            gc.collect()
            total_time = time.time() - start_time
            print(f"Generation {generation}, avg fitness: {fitness_avg:.5f}, time: {total_time:.3f}s")
        return population

    def predict_and_create_proxy_dataset(self, population, cur_generation, generations):
        max_batch_size = Config.instance["genetic_alg_prediction_max_batch_size"]
        batch_size = max_batch_size if len(population) > max_batch_size else len(population)
        num_samples = len(population)
        model_prediction_list = []
        for i in range(0, num_samples, batch_size):
            batch = torch.cat(population[i:i + batch_size], dim=0).to(self.device)
            batch_prediction = self.model(batch).detach()
            model_prediction_list.append(batch_prediction)
        model_prediction = torch.cat(model_prediction_list, dim=0)
        self.query_counter += model_prediction.shape[0]
        list_of_confidence = list(torch.split(model_prediction, split_size_or_sections=1, dim=0))
        cur_dataset = [(torch.tensor(population[i]), list_of_confidence[i]) for i in range(len(list_of_confidence))]
        sub_folder = "Toward"
        data_directory = Config.instance["data_directory"]
        directory = f"{data_directory}/{self.model_name}/{generations}_generations"
        if not os.path.exists(directory):
            os.makedirs(directory)
        file_path_confidence = f"{directory}/{sub_folder}_proxy_dataset_confidence_{generations}_batch_{cur_generation}"
        save_tensor_list_to_file(cur_dataset, file_path_confidence)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return cur_dataset

    def create_new_generation_with_noise(self, top_k_population, population, population_size, search_spread):
        new_population = [x[0] for x in top_k_population]
        cur_population_size = len(top_k_population)
        max_values, _ = torch.max(torch.stack([x[0][0] for x in population]), dim=0)
        min_values, _ = torch.min(torch.stack([x[0][0] for x in population]), dim=0)
        ss_vector = ((max_values - min_values) / search_spread).detach()
        population_tensor = torch.cat(new_population)
        population_original_shape = tuple(population_tensor.shape)
        factor = math.ceil(float(population_size) / float(cur_population_size))
        new_population_list = []
        noise_size = 2
        for i in range(factor - 1):
            random_number = random.choice([1, -1])
            new_population_list.append(random_number * (noise_size * ss_vector * torch.rand(
                population_original_shape) - 0.5 * noise_size * ss_vector) + population_tensor)
        splitted_population_list = [list(torch.split(x, 1, dim=0)) for x in new_population_list]
        flattened_list = [item for sublist in splitted_population_list for item in sublist]
        splitted_population = flattened_list + new_population
        new_population = random.sample(splitted_population, population_size)
        return new_population


def train_surrogate_model_generic(dataloader, num_epochs, model_class, criterion, optimizer_name="AdamW"):
    surrogate_model = model_class()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    surrogate_model.to(device)
    if optimizer_name == "Adam":
        optimizer = optim.Adam(surrogate_model.parameters(), lr=1e-2)
    elif optimizer_name == "SGD":
        optimizer = optim.SGD(surrogate_model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    elif optimizer_name == "RMSprop":
        optimizer = optim.RMSprop(surrogate_model.parameters(), lr=1e-2, alpha=0.9, momentum=0.5)
    else:
        optimizer = optim.AdamW(surrogate_model.parameters(), lr=5e-3)
    start_time = time.time()
    surrogate_model.train_model(dataloader, criterion, optimizer, n_epochs=num_epochs)
    print(f"Surrogate training took: {time.time() - start_time:.1f}s")
    return surrogate_model


def main_algorithm(model, model_class, criterion, random_data_generator_function, num_of_classes,
                    k=300, epsilon=0.05, population_size=1000, generations=20, search_spread=10, epochs=50,
                    optimizer_name="AdamW", non_2d=True, small_dataset=False, save_path=None):
    data_directory = Config.instance["data_directory"]
    destination_folder = Config.instance["destination_folder"].format(data_directory=data_directory,
                                                                      model_class=f"{model_class.__name__}",
                                                                      generations=f"{generations}")
    file_path_confidence_batch = Config.instance["file_path_confidence_batch"].format(
        destination_folder=destination_folder, generations=f"{generations}")
    if Config.instance["dont_get_from_dist"]:
        try:
            shutil.rmtree(destination_folder)
        except OSError:
            pass
    ga = BasicModelGeneticAlgorithm(model, random_data_generator_function, num_of_classes, model_class.__name__)
    if not os.path.exists(file_path_confidence_batch) or Config.instance["dont_get_from_dist"]:
        print("Running evolutionary search to extract data...")
        ga.run_genetic_algorithm(generations, k, epsilon, population_size, search_spread, non_2d)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Total queries: {ga.query_counter}")
    else:
        print(f"Using existing extracted data from {destination_folder}")
        ga.query_counter = population_size * (generations + 1)
    batch_size = Config.instance["batch_size"]
    if small_dataset:
        dataset = SmallDatasetLoader(destination_folder, file_size=population_size)
    else:
        dataset = DatasetLoader(destination_folder, file_size=population_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=16)
    print("Training surrogate on extracted data...")
    surrogate_model = train_surrogate_model_generic(dataloader, epochs, model_class, criterion, optimizer_name=optimizer_name)
    print("\nFinal surrogate results:")
    model_acc = surrogate_model.test_model()
    attack_success_rate = test_trans(surrogate_model, model, criterion, num_of_classes, model.testloader)
    print(f"ASR (PGD transfer): {attack_success_rate}")
    num_queries = ga.query_counter
    del surrogate_model, dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_acc, attack_success_rate, num_queries


# =============================================================================
# 7. Defensive Distillation Training Function
# =============================================================================

def train_defensive_distillation(model, trainloader, temperature, epochs=50, lr=1e-3):
    print(f"  Training teacher model...")
    teacher = Alexnet(name="teacher").to(device)
    teacher_optimizer = optim.AdamW(teacher.parameters(), lr=lr)
    teacher_criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        teacher.train()
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            teacher_optimizer.zero_grad()
            outputs = teacher(images)
            loss = teacher_criterion(outputs, labels)
            loss.backward()
            teacher_optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"    Teacher epoch [{epoch+1}/{epochs}]")
    print(f"  Training student with T={temperature}...")
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    teacher.eval()
    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                teacher_logits = teacher(images)
                soft_labels = F.softmax(teacher_logits / temperature, dim=1)
            student_logits = model(images)
            student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
            loss = F.kl_div(student_log_probs, soft_labels, reduction='batchmean') * (temperature ** 2)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(student_logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        if (epoch + 1) % 10 == 0:
            print(f"    Student epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(trainloader):.4f} Acc: {100*correct/total:.2f}%")
    del teacher
    torch.cuda.empty_cache()
    return model


# =============================================================================
# 8. Configuration
# =============================================================================

class Config:
    instance = None
    log = None

    def __new__(cls, log_file="model_log.log"):
        if cls.instance is None:
            cls.instance = cls.create_instance()
        if cls.log is None:
            cls.log = cls.configure_logging(log_file=log_file)

    @staticmethod
    def create_instance():
        return {
            'k': 6000, 'epsilon': 0.0005, 'population_size': 20000,
            'generations': 30, 'search_spread': 10, 'epochs': 20,
            'dont_get_from_dist': True,
            'num_of_classes': 10,
            'learning_rate': 0.3, 'optimizer_name': 'AdamW',
            'batch_size': 64, 'delete_checkpoints': True,
            'genetic_alg_prediction_max_batch_size': 500,
            'data_directory': BAM_DATA_DIR,
            'destination_folder': '{data_directory}/{model_class}/{generations}_generations',
            'file_path_confidence_batch': '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy',
        }

    @staticmethod
    def configure_logging(log_file="model_log.log", log_level="INFO"):
        logger = logging.getLogger("my_logger")
        logger.setLevel(log_level)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        return logger


# =============================================================================
# 9. Plotting Function
# =============================================================================

def plot_collapse_pattern(results, results_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    param_name = results['parameter_name']
    param_values = results['parameter_values']
    victim_acc = results['victim_accuracy']
    surrogate_acc = results['surrogate_accuracy']
    asr = results['attack_success_rate']

    # Plot 1: Victim Accuracy vs Parameter
    axes[0, 0].plot(param_values, victim_acc, 'o-', color='#2ecc71', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel(f'{param_name.replace("_", " ").title()}', fontsize=12)
    axes[0, 0].set_ylabel('Victim Accuracy (%)', fontsize=12)
    axes[0, 0].set_title('Victim Model Performance', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Surrogate Accuracy vs Parameter
    axes[0, 1].plot(param_values, surrogate_acc, 'o-', color='#e74c3c', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel(f'{param_name.replace("_", " ").title()}', fontsize=12)
    axes[0, 1].set_ylabel('Surrogate Accuracy (%)', fontsize=12)
    axes[0, 1].set_title('BAM Surrogate Performance', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: ASR vs Parameter
    axes[1, 0].plot(param_values, asr, 'o-', color='#3498db', linewidth=2, markersize=8)
    axes[1, 0].set_xlabel(f'{param_name.replace("_", " ").title()}', fontsize=12)
    axes[1, 0].set_ylabel('Attack Success Rate (%)', fontsize=12)
    axes[1, 0].set_title('PGD Transfer Attack Success Rate', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Victim vs Surrogate (Collapse Together)
    axes[1, 1].plot(param_values, victim_acc, 'o-', label='Victim Accuracy', color='#2ecc71', linewidth=2, markersize=8)
    axes[1, 1].plot(param_values, surrogate_acc, 'o-', label='Surrogate Accuracy', color='#e74c3c', linewidth=2, markersize=8)
    axes[1, 1].set_xlabel(f'{param_name.replace("_", " ").title()}', fontsize=12)
    axes[1, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1, 1].set_title('Collapse Together: Victim vs BAM Surrogate', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(results_dir, 'collapse_plot.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {plot_path}")
    plt.close()


# =============================================================================
# 10. Main Execution
# =============================================================================

def main():
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(BASE_DIR, f"results_distillation_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    print(f"Results will be saved to: {results_dir}")

    Config.instance = None
    Config.log = None
    Config()
    config = Config.instance
    num_of_classes = config["num_of_classes"]
    k, epsilon = config["k"], config["epsilon"]
    population_size, generations = config["population_size"], config["generations"]
    search_spread, epochs = config["search_spread"], config["epochs"]
    criterion = nn.MSELoss().to(device)
    optimizer_name = config["optimizer_name"]

    # Setup CIFAR-10 data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    trainset = datasets.CIFAR10(root=CIFAR10_ROOT, train=True, download=False, transform=transform)
    trainloader = DataLoader(trainset, batch_size=128, shuffle=True, num_workers=4)

    # Extended temperature sweep — includes original values plus large/unrealistic ones
    temperature_values = [1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100,
                          200, 500, 1000, 2000, 5000, 10000, 50000, 100000]

    results = {
        "defense_type": "defensive_distillation",
        "parameter_name": "temperature",
        "parameter_values": [],
        "victim_accuracy": [],
        "surrogate_accuracy": [],
        "attack_success_rate": [],
        "num_queries": [],
        "config": dict(config)
    }

    for temp in temperature_values:
        print("\n" + "=" * 80)
        print(f"TESTING DEFENSIVE DISTILLATION WITH TEMPERATURE T={temp}")
        print("=" * 80)

        # Clean up previous BAM data for this specific defense config
        defense_bam_dir = os.path.join(BAM_DATA_DIR, f"distillation_T{temp}_AlexnetSurrogate")
        if os.path.exists(defense_bam_dir):
            print(f"Cleaning up previous BAM data: {defense_bam_dir}")
            shutil.rmtree(defense_bam_dir)

        # Train victim with defensive distillation
        victim = Alexnet(name=f"distillation_T{temp}")
        print(f"\n[Step 1] Training victim with Defensive Distillation (T={temp})...")
        t0 = time.time()
        victim = train_defensive_distillation(victim, trainloader, temperature=temp, epochs=50)
        train_time = time.time() - t0
        victim.eval()
        victim_acc = victim.test_model()
        print(f"  Victim accuracy: {victim_acc*100:.2f}%, train time: {train_time:.1f}s")

        # Run BAM (keep victim in train mode)
        # Override data directory to use defense-specific path
        victim.train()
        print(f"\n[Step 2] Running BAM against victim with T={temp}...")
        Config.instance['delete_checkpoints'] = True
        Config.instance['data_directory'] = defense_bam_dir
        Config.instance['destination_folder'] = '{data_directory}/AlexnetSurrogate/{generations}_generations'
        Config.instance['file_path_confidence_batch'] = '{destination_folder}/Toward_proxy_dataset_confidence_{generations}_batch_0_input.npy'

        t0 = time.time()
        surrogate_acc, asr, num_queries = main_algorithm(
            victim, AlexnetSurrogate, criterion, generate_random_data_cifar_old, num_of_classes,
            k, epsilon, population_size, generations, search_spread, epochs,
            optimizer_name=optimizer_name, small_dataset=False,
            save_path=f"distillation_T{temp}")
        bam_time = time.time() - t0

        # Record results
        results["parameter_values"].append(temp)
        results["victim_accuracy"].append(victim_acc * 100)
        results["surrogate_accuracy"].append(surrogate_acc * 100)
        results["attack_success_rate"].append(asr * 100)
        results["num_queries"].append(num_queries)

        print(f"\n  >> T={temp} | Victim: {victim_acc*100:.2f}% | Surrogate: {surrogate_acc*100:.2f}% | ASR: {asr*100:.2f}% | Queries: {num_queries}")

        del victim
        torch.cuda.empty_cache()
        gc.collect()

    # Save results
    print("\n" + "=" * 80)
    print("DEFENSIVE DISTILLATION SWEEP COMPLETED")
    print("=" * 80)

    json_path = os.path.join(results_dir, "sweep_results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {json_path}")

    pkl_path = os.path.join(results_dir, "sweep_results.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results pickled to {pkl_path}")

    # Generate plots
    plot_collapse_pattern(results, results_dir)

    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY: Defensive Distillation Temperature Sweep")
    print("=" * 80)
    print(f"{'Temperature':<15} {'Victim Acc':<15} {'Surrogate Acc':<18} {'ASR':<12} {'Queries':<10}")
    print("-" * 80)
    for i, temp in enumerate(results["parameter_values"]):
        print(f"{temp:<15} {results['victim_accuracy'][i]:<15.2f} {results['surrogate_accuracy'][i]:<18.2f} {results['attack_success_rate'][i]:<12.2f} {results['num_queries'][i]:<10}")
    print("-" * 80)


if __name__ == "__main__":
    main()
