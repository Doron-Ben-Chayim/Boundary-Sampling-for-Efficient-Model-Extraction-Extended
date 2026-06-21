"""
ResNet variants for CIFAR-100 surrogate training.

Contains the building blocks (BasicBlock, Bottleneck) and the two
top-level model classes used in the paper:
  - ResNetCIFAR — base ResNet adapted for 32x32 CIFAR inputs
  - ResNetCIFARSurrogate — the actual surrogate trained from BAM-generated queries
    (Table 9 CIFAR-100 row, Table 12 CIFAR-100 distillation/gradient-reg sweeps)

Source: extracted byte-for-byte from scripts/sweep_distillation_cifar100.py
(MD5 ef546195 for ResNetCIFAR, dc54e92c for ResNetCIFARSurrogate, both
identical with scripts/sweep_gradient_reg_cifar100.py).

Note: the hyperparam-sweep variants of these classes in scripts have slightly
different code (smaller / different default args). The version chosen here is
the largest and most-featured.
"""
import math
from typing import List, Optional, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# Source constant: scripts/legacy/sweep_distillation_cifar100.py sets
# NUM_CLASSES = 100 at module scope. Lifted here as a module-scope default
# so the surrogate's `__init__(num_classes=NUM_CLASSES)` default resolves.
# Override at construction time for non-CIFAR-100 use cases.
NUM_CLASSES = 100


# `one_hot_encode` is referenced inside ResNetCIFARSurrogate (lines ~221, 224).
# In the legacy script it comes from a different module; in the unified lib
# it lives in models.mnist_classifier. Import here so the lifted class works.
try:
    from models.mnist_classifier import one_hot_encode
except ImportError:
    # Fallback definition matching the source's signature: (label_int, num_classes) -> one-hot tensor
    def one_hot_encode(label, num_classes):
        v = torch.zeros(num_classes)
        v[int(label)] = 1.0
        return v


class BasicBlock(nn.Module):
    """Basic residual block for ResNet."""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    """Bottleneck residual block for ResNet."""
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.dropout(out)
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetCIFAR(nn.Module):
    """
    ResNet modified for 32x32 CIFAR images.

    Key modifications from standard ResNet:
    - Uses 3x3 initial conv instead of 7x7
    - No initial max pooling
    - Feature map sizes: 32 -> 32 -> 16 -> 8 -> 4
    """

    def __init__(self, block, num_blocks, num_classes=100, dropout_rate=0.0, fc_dropout=0.5):
        super().__init__()
        self.in_planes = 64
        self.dropout_rate = dropout_rate

        # Initial conv: 3x3 instead of 7x7, stride 1 instead of 2, no max pool
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        # Residual layers
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)   # 32x32
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)  # 16x16
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)  # 8x8
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)  # 4x4

        # Global average pooling + classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_dropout = nn.Dropout(fc_dropout)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, self.dropout_rate))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc_dropout(out)
        out = self.fc(out)
        return out


class ResNetCIFARSurrogate(nn.Module):
    """ResNetCIFAR surrogate model (pretrained=False, 32px, KD)."""

    def __init__(self, num_classes=NUM_CLASSES):
        super(ResNetCIFARSurrogate, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.test_accuracy_list = []

        # Create model (ResNet-50 modified for 32x32)
        self.model = resnet50_cifar(num_classes=num_classes, dropout_rate=SURROGATE_DROPOUT, fc_dropout=SURROGATE_DROPOUT)

        # Create test loader (32px)
        transform_test = get_surrogate_test_transforms()
        testset = datasets.CIFAR100(root=str(repo_config.CIFAR100_DIR), train=False, download=False, transform=transform_test)
        self.testloader = DataLoader(testset, batch_size=SURROGATE_BATCH_SIZE,
                                     shuffle=False, num_workers=2, pin_memory=True)

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x)
        x = x.to(self.device)
        return self.model(x)

    def train_model(self, train_loader, criterion, optimizer, n_epochs=10, print_every=500,
                    model_name="ResNetCIFAR_surrogate_model"):
        """Train surrogate with KD from soft labels."""
        model, best_val_accuracy, best_model_state_dict, start_epoch = prepare_for_training(self, model_name, optimizer)

        # Setup KD training components
        kd_criterion = nn.CrossEntropyLoss(label_smoothing=SURROGATE_LABEL_SMOOTHING)
        scaler = GradScaler('cuda', enabled=True)

        # Cosine scheduler with warmup
        total_steps = len(train_loader) * n_epochs
        warmup_steps = len(train_loader) * SURROGATE_WARMUP_EPOCHS

        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return max(0.01, 0.5 * (1 + np.cos(progress * np.pi)))

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # Augmentation for extracted data (32px)
        augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])

        best_val_acc_for_early_stop = 0.0
        epochs_without_improvement = 0

        for epoch in range(start_epoch, n_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()

            self.train()
            if model is not None:
                model.train()

            for i, (inputs, labels) in enumerate(train_loader, 0):
                inputs = inputs.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                # Handle label conversion (one-hot soft labels from BAM)
                try:
                    labels = labels.view(-1, NUM_CLASSES).float()
                except:
                    labels = torch.tensor(list(
                        map(lambda x: one_hot_encode(x, NUM_CLASSES), labels))).float().to(self.device)

                # Apply augmentation (per-image; RandomResizedCrop needs 3D tensors)
                inputs = torch.stack([augment(img) for img in inputs])

                # Mixup on soft labels
                if SURROGATE_MIXUP_ALPHA > 0:
                    lam = np.random.beta(SURROGATE_MIXUP_ALPHA, SURROGATE_MIXUP_ALPHA)
                    index = torch.randperm(inputs.size(0), device=inputs.device)
                    inputs = lam * inputs + (1 - lam) * inputs[index]
                    labels = lam * labels + (1 - lam) * labels[index]

                optimizer.zero_grad(set_to_none=True)

                with autocast('cuda', enabled=True):
                    if model is not None:
                        outputs = model(inputs)
                    else:
                        outputs = self(inputs)

                    # Knowledge Distillation loss
                    student_logits = outputs / SURROGATE_TEMPERATURE
                    teacher_logits = labels / SURROGATE_TEMPERATURE

                    loss_kd = F.kl_div(
                        F.log_softmax(student_logits, dim=1),
                        F.softmax(teacher_logits, dim=1),
                        reduction='batchmean'
                    ) * (SURROGATE_TEMPERATURE ** 2)

                    hard_labels = torch.argmax(labels, dim=1)
                    loss_ce = kd_criterion(outputs, hard_labels)

                    loss = 0.7 * loss_kd + 0.3 * loss_ce

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                if scheduler is not None:
                    scheduler.step()

                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                _, labels_idx = torch.max(labels, 1)
                total += labels.size(0)
                correct += (predicted == labels_idx).sum().item()

                if i % print_every == print_every - 1:
                    print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / total:.3f} '
                          f'accuracy: {100 * correct / total:.2f}% '
                          f'lr: {optimizer.param_groups[0]["lr"]:.6f}')

            epoch_time = time.time() - start_time
            print(f'Epoch {epoch + 1} took {epoch_time:.1f}s, '
                  f'train_loss: {running_loss / total:.4f}, train_acc: {100 * correct / total:.2f}%')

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
                print(f"  New best model! Val Acc: {100 * validation_accuracy:.2f}%")

            # Early stopping
            if validation_accuracy > best_val_acc_for_early_stop + 0.001:
                best_val_acc_for_early_stop = validation_accuracy
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                print(f"  No improvement for {epochs_without_improvement}/{EARLY_STOP_PATIENCE} epochs")

            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"Max accuracy: {max(self.test_accuracy_list):.4f} at epoch "
              f"{self.test_accuracy_list.index(max(self.test_accuracy_list)) + 1}")

    def validate_model(self):
        correct = 0
        total = 0
        self.eval()
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"Accuracy on test set is: {100 * acc:.2f}%")
        self.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc

    def test_model(self):
        correct = 0
        total = 0
        self.eval()
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        print(f"The accuracy of the substitute (stolen) model f' is: {100 * acc:.2f}%")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return acc
