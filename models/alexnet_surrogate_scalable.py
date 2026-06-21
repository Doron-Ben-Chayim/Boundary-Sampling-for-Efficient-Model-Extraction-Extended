import time
import io

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.parallel
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision.transforms as transforms

from bam.utility import prepare_for_training


class ImageNetParquetDataset(Dataset):
    """Dataset for loading ImageNet images from parquet files."""
    
    def __init__(self, parquet_path, transform=None):
        self.df = pd.read_parquet(parquet_path, engine='pyarrow')
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_bytes = row['image']['bytes']
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        label = row['label']
        if self.transform:
            image = self.transform(image)
        return image, label


class AlexnetSurrogateScalable(nn.Module):
    def __init__(self, num_classes=1000, resolution=32, parquet_path=None):
        super(AlexnetSurrogateScalable, self).__init__()
        self.resolution = resolution
        self.num_classes = num_classes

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

        # Use num_classes parameter here
        self.fc3 = nn.Linear(256, num_classes)
        self.fc3.bias.data.normal_(0, 0.01)
        self.fc3.bias.data.fill_(0)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.test_accuracy_list = []

        # Create testloader from parquet if provided
        if parquet_path is not None:
            transform = transforms.Compose([
                transforms.Resize(int(resolution * 1.14)),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
            testset = ImageNetParquetDataset(parquet_path, transform=transform)
            self.testloader = DataLoader(testset, batch_size=64, shuffle=False, 
                                         num_workers=4, pin_memory=True)
        else:
            self.testloader = None

    def make_residue_block(self, in_channels, out_channels, stride):
        return nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1
            ),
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

    def train_model(
        self,
        train_loader,
        criterion,
        optimizer,
        n_epochs=10,
        print_every=500,
        model_name="Alexnet_surrogate_model",
    ):
        model, best_val_accuracy, best_model_state_dict, start_epoch = (
            prepare_for_training(self, model_name, optimizer)
        )
        for epoch in range(start_epoch, n_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()
            start_time_epoch = time.time()
            for i, (inputs, labels) in enumerate(train_loader, 0):
                # Infer resolution from input size
                batch_size = inputs.shape[0]
                total_elements = inputs.numel()
                elements_per_sample = total_elements // batch_size
                inferred_res = int((elements_per_sample / 3) ** 0.5)
                
                inputs = inputs.view(batch_size, 3, inferred_res, inferred_res).detach().clone()
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                if torch.cuda.is_available():
                    outputs = model(inputs)
                else:
                    outputs = self(inputs)
                
                # Handle label reshaping - squeeze if needed
                if labels.dim() == 3:
                    labels = labels.squeeze(1)
                labels = labels.view(batch_size, -1).float().detach().clone().requires_grad_(True)
                
                outputs, labels = outputs.to(self.device), labels.to(self.device)
                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                _, labels_idx = torch.max(labels.data, 1)
                correct += (predicted == labels_idx).sum().item()

                if i % print_every == print_every - 1:
                    finish_time = time.time()
                    total_time = finish_time - start_time
                    print(
                        "[%d, %5d] loss: %.3f accuracy: %.3f time: %.3f seconds"
                        % (
                            epoch + 1,
                            i + 1,
                            running_loss / print_every,
                            100 * correct / total,
                            total_time,
                        )
                    )
                    running_loss = 0.0
                    correct = 0
                    total = 0
                    start_time = time.time()
                    
            finish_time_epoch = time.time()
            total_time_epoch = finish_time_epoch - start_time_epoch
            print(f"Epoch {epoch + 1} took {total_time_epoch:.2f} seconds")
            
            validation_accuracy = self.validate_model()
            self.test_accuracy_list.append(validation_accuracy)
            
            # Save checkpoint
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": self.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "test_accuracy_list": self.test_accuracy_list,
            }
            directory = f"checkpoints/{self.__class__.__name__}"
            torch.save(checkpoint, f"./{directory}/{model_name}.pth")
            
            if validation_accuracy > best_val_accuracy:
                best_val_accuracy = validation_accuracy
                best_model_state_dict = checkpoint.copy()
                torch.save(
                    best_model_state_dict,
                    f"./{directory}/best_accuracy_{model_name}.pth",
                )
            print("Saved model checkpoint!")
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(
            f"Max accuracy during training: {max(self.test_accuracy_list):.4f} "
            f"on epoch {self.test_accuracy_list.index(max(self.test_accuracy_list)) + 1}"
        )

    def validate_model(self):
        if self.testloader is None:
            print("Warning: No testloader configured, skipping validation")
            return 0.0
            
        correct = 0
        total = 0
        model = None
        if torch.cuda.is_available():
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            model = nn.DataParallel(self, device_ids=gpu_list).to(self.device)
        
        with torch.no_grad():
            for images, labels in self.testloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                if torch.cuda.is_available():
                    outputs = model(images)
                else:
                    outputs = self(images)
                    
                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total
        print(f"Validation accuracy: {100 * accuracy:.2f}%")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return accuracy

    def test_model(self):
        return self.validate_model()


class AlexnetSurrogateMedium(nn.Module):
    """
    Medium-capacity surrogate for 224x224 resolution images.
    Increased channel counts and deeper architecture compared to AlexnetSurrogateScalable.
    """
    def __init__(self, num_classes=1000, resolution=224, parquet_path=None):
        super(AlexnetSurrogateMedium, self).__init__()
        self.resolution = resolution
        self.num_classes = num_classes

        # Increased initial channels from 48 to 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, stride=1, padding=2)
        self.conv1.bias.data.normal_(0, 0.01)
        self.conv1.bias.data.fill_(0)
        self.relu = nn.ReLU()
        self.lrn = nn.LocalResponseNorm(2)
        self.pad = nn.MaxPool2d(3, stride=2)
        self.batch_norm1 = nn.BatchNorm2d(64, eps=0.001)

        # Increased channel counts: 64->192->256->256->192
        self.layer1 = self.make_residue_block(64, 192, stride=1)
        self.layer2 = self.make_residue_block(192, 256, stride=2)
        self.layer3 = self.make_residue_block(256, 256, stride=1)
        self.layer4 = self.make_residue_block(256, 192, stride=2)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Increased FC layer sizes: 192->1024->512->num_classes
        self.fc1 = nn.Linear(192, 1024)
        self.fc1.bias.data.normal_(0, 0.01)
        self.fc1.bias.data.fill_(0)
        self.drop = nn.Dropout(p=0.5)
        self.batch_norm2 = nn.BatchNorm1d(1024, eps=0.001)

        self.fc2 = nn.Linear(1024, 512)
        self.fc2.bias.data.normal_(0, 0.01)
        self.fc2.bias.data.fill_(0)
        self.batch_norm3 = nn.BatchNorm1d(512, eps=0.001)

        self.fc3 = nn.Linear(512, num_classes)
        self.fc3.bias.data.normal_(0, 0.01)
        self.fc3.bias.data.fill_(0)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.test_accuracy_list = []

        # Create testloader from parquet if provided
        if parquet_path is not None:
            transform = transforms.Compose([
                transforms.Resize(int(resolution * 1.14)),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
            testset = ImageNetParquetDataset(parquet_path, transform=transform)
            self.testloader = DataLoader(testset, batch_size=64, shuffle=False,
                                         num_workers=4, pin_memory=True)
        else:
            self.testloader = None

    def make_residue_block(self, in_channels, out_channels, stride):
        return nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1
            ),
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

    def train_model(
        self,
        train_loader,
        criterion,
        optimizer,
        n_epochs=10,
        print_every=500,
        model_name="Alexnet_medium_surrogate_model",
    ):
        model, best_val_accuracy, best_model_state_dict, start_epoch = (
            prepare_for_training(self, model_name, optimizer)
        )
        for epoch in range(start_epoch, n_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()
            start_time_epoch = time.time()
            for i, (inputs, labels) in enumerate(train_loader, 0):
                # Infer resolution from input size
                batch_size = inputs.shape[0]
                total_elements = inputs.numel()
                elements_per_sample = total_elements // batch_size
                inferred_res = int((elements_per_sample / 3) ** 0.5)

                inputs = inputs.view(batch_size, 3, inferred_res, inferred_res).detach().clone()
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                if torch.cuda.is_available():
                    outputs = model(inputs)
                else:
                    outputs = self(inputs)

                # Handle label reshaping - squeeze if needed
                if labels.dim() == 3:
                    labels = labels.squeeze(1)
                labels = labels.view(batch_size, -1).float().detach().clone().requires_grad_(True)

                outputs, labels = outputs.to(self.device), labels.to(self.device)
                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                _, labels_idx = torch.max(labels.data, 1)
                correct += (predicted == labels_idx).sum().item()

                if i % print_every == print_every - 1:
                    finish_time = time.time()
                    total_time = finish_time - start_time
                    print(
                        "[%d, %5d] loss: %.3f accuracy: %.3f time: %.3f seconds"
                        % (
                            epoch + 1,
                            i + 1,
                            running_loss / print_every,
                            100 * correct / total,
                            total_time,
                        )
                    )
                    running_loss = 0.0
                    correct = 0
                    total = 0
                    start_time = time.time()

            finish_time_epoch = time.time()
            total_time_epoch = finish_time_epoch - start_time_epoch
            print(f"Epoch {epoch + 1} took {total_time_epoch:.2f} seconds")

            validation_accuracy = self.validate_model()
            self.test_accuracy_list.append(validation_accuracy)

            # Save checkpoint
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": self.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "test_accuracy_list": self.test_accuracy_list,
            }
            directory = f"checkpoints/{self.__class__.__name__}"
            torch.save(checkpoint, f"./{directory}/{model_name}.pth")

            if validation_accuracy > best_val_accuracy:
                best_val_accuracy = validation_accuracy
                best_model_state_dict = checkpoint.copy()
                torch.save(
                    best_model_state_dict,
                    f"./{directory}/best_accuracy_{model_name}.pth",
                )
            print("Saved model checkpoint!")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(
            f"Max accuracy during training: {max(self.test_accuracy_list):.4f} "
            f"on epoch {self.test_accuracy_list.index(max(self.test_accuracy_list)) + 1}"
        )

    def validate_model(self):
        if self.testloader is None:
            print("Warning: No testloader configured, skipping validation")
            return 0.0

        correct = 0
        total = 0
        model = None
        if torch.cuda.is_available():
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            model = nn.DataParallel(self, device_ids=gpu_list).to(self.device)

        with torch.no_grad():
            for images, labels in self.testloader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                if torch.cuda.is_available():
                    outputs = model(images)
                else:
                    outputs = self(images)

                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total
        print(f"Validation accuracy: {100 * accuracy:.2f}%")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return accuracy

    def test_model(self):
        return self.validate_model()


class AlexnetSurrogateLarge(nn.Module):
    """
    Large-capacity surrogate for 384x384+ resolution images.
    Significantly increased channel counts and deeper architecture.
    """
    def __init__(self, num_classes=1000, resolution=384, parquet_path=None):
        super(AlexnetSurrogateLarge, self).__init__()
        self.resolution = resolution
        self.num_classes = num_classes

        # Increased initial channels from 48 to 96
        self.conv1 = nn.Conv2d(3, 96, kernel_size=7, stride=2, padding=3)
        self.conv1.bias.data.normal_(0, 0.01)
        self.conv1.bias.data.fill_(0)
        self.relu = nn.ReLU()
        self.lrn = nn.LocalResponseNorm(2)
        self.pad = nn.MaxPool2d(3, stride=2)
        self.batch_norm1 = nn.BatchNorm2d(96, eps=0.001)

        # Significantly increased channel counts: 96->256->384->384->256
        # Added extra layer for more capacity
        self.layer1 = self.make_residue_block(96, 256, stride=1)
        self.layer2 = self.make_residue_block(256, 384, stride=2)
        self.layer3 = self.make_residue_block(384, 384, stride=1)
        self.layer4 = self.make_residue_block(384, 384, stride=1)  # Extra layer
        self.layer5 = self.make_residue_block(384, 256, stride=2)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Larger FC layers: 256->2048->1024->num_classes
        self.fc1 = nn.Linear(256, 2048)
        self.fc1.bias.data.normal_(0, 0.01)
        self.fc1.bias.data.fill_(0)
        self.drop1 = nn.Dropout(p=0.5)
        self.batch_norm2 = nn.BatchNorm1d(2048, eps=0.001)

        self.fc2 = nn.Linear(2048, 1024)
        self.fc2.bias.data.normal_(0, 0.01)
        self.fc2.bias.data.fill_(0)
        self.drop2 = nn.Dropout(p=0.5)
        self.batch_norm3 = nn.BatchNorm1d(1024, eps=0.001)

        self.fc3 = nn.Linear(1024, num_classes)
        self.fc3.bias.data.normal_(0, 0.01)
        self.fc3.bias.data.fill_(0)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.test_accuracy_list = []

        # Create testloader from parquet if provided
        if parquet_path is not None:
            transform = transforms.Compose([
                transforms.Resize(int(resolution * 1.14)),
                transforms.CenterCrop(resolution),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
            testset = ImageNetParquetDataset(parquet_path, transform=transform)
            self.testloader = DataLoader(testset, batch_size=32, shuffle=False,  # Reduced batch size
                                         num_workers=4, pin_memory=True)
        else:
            self.testloader = None

    def make_residue_block(self, in_channels, out_channels, stride):
        return nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1
            ),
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
        x = self.layer5(x)

        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)

        x = self.fc1(x)
        x = self.drop1(x)
        x = self.batch_norm2(x)

        x = self.fc2(x)
        x = self.drop2(x)
        x = self.batch_norm3(x)

        x = self.fc3(x)

        return x

    def train_model(
        self,
        train_loader,
        criterion,
        optimizer,
        n_epochs=10,
        print_every=500,
        model_name="Alexnet_large_surrogate_model",
    ):
        model, best_val_accuracy, best_model_state_dict, start_epoch = (
            prepare_for_training(self, model_name, optimizer)
        )
        for epoch in range(start_epoch, n_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            start_time = time.time()
            start_time_epoch = time.time()
            for i, (inputs, labels) in enumerate(train_loader, 0):
                # Infer resolution from input size
                batch_size = inputs.shape[0]
                total_elements = inputs.numel()
                elements_per_sample = total_elements // batch_size
                inferred_res = int((elements_per_sample / 3) ** 0.5)

                inputs = inputs.view(batch_size, 3, inferred_res, inferred_res).detach().clone()
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                if torch.cuda.is_available():
                    outputs = model(inputs)
                else:
                    outputs = self(inputs)

                # Handle label reshaping - squeeze if needed
                if labels.dim() == 3:
                    labels = labels.squeeze(1)
                labels = labels.view(batch_size, -1).float().detach().clone().requires_grad_(True)

                outputs, labels = outputs.to(self.device), labels.to(self.device)
                loss = criterion(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                _, labels_idx = torch.max(labels.data, 1)
                correct += (predicted == labels_idx).sum().item()

                if i % print_every == print_every - 1:
                    finish_time = time.time()
                    total_time = finish_time - start_time
                    print(
                        "[%d, %5d] loss: %.3f accuracy: %.3f time: %.3f seconds"
                        % (
                            epoch + 1,
                            i + 1,
                            running_loss / print_every,
                            100 * correct / total,
                            total_time,
                        )
                    )
                    running_loss = 0.0
                    correct = 0
                    total = 0
                    start_time = time.time()

            finish_time_epoch = time.time()
            total_time_epoch = finish_time_epoch - start_time_epoch
            print(f"Epoch {epoch + 1} took {total_time_epoch:.2f} seconds")

            validation_accuracy = self.validate_model()
            self.test_accuracy_list.append(validation_accuracy)

            # Save checkpoint
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": self.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "test_accuracy_list": self.test_accuracy_list,
            }
            directory = f"checkpoints/{self.__class__.__name__}"
            torch.save(checkpoint, f"./{directory}/{model_name}.pth")

            if validation_accuracy > best_val_accuracy:
                best_val_accuracy = validation_accuracy
                best_model_state_dict = checkpoint.copy()
                torch.save(
                    best_model_state_dict,
                    f"./{directory}/best_accuracy_{model_name}.pth",
                )
            print("Saved model checkpoint!")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(
            f"Max accuracy during training: {max(self.test_accuracy_list):.4f} "
            f"on epoch {self.test_accuracy_list.index(max(self.test_accuracy_list)) + 1}"
        )

    def validate_model(self):
        if self.testloader is None:
            print("Warning: No testloader configured, skipping validation")
            return 0.0

        correct = 0
        total = 0
        model = None
        if torch.cuda.is_available():
            num_of_gpus = torch.cuda.device_count()
            gpu_list = list(range(num_of_gpus))
            model = nn.DataParallel(self, device_ids=gpu_list).to(self.device)

        with torch.no_grad():
            for images, labels in self.testloader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                if torch.cuda.is_available():
                    outputs = model(images)
                else:
                    outputs = self(images)

                _, predicted = torch.max(outputs, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total
        print(f"Validation accuracy: {100 * accuracy:.2f}%")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return accuracy

    def test_model(self):
        return self.validate_model()