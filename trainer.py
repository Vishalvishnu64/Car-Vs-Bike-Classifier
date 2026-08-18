import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import DatasetManager
from model import get_data_transforms, CustomImageDataset, build_classifier_model

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved_results')
os.makedirs(RESULTS_DIR, exist_ok=True)

class TrainingPipeline:
    def __init__(self):
        self.status = "idle"  # idle, training, completed, error
        self.current_epoch = 0
        self.total_epochs = 0
        self.progress_pct = 0.0
        self.error_message = None
        self.history = {
            'epochs': [],
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        self.config = {}

    def get_status(self):
        return {
            'status': self.status,
            'current_epoch': self.current_epoch,
            'total_epochs': self.total_epochs,
            'progress_pct': round(self.progress_pct, 1),
            'error_message': self.error_message,
            'history': self.history,
            'config': self.config
        }

    def train(self, config=None):
        """
        Execute full training workflow using transfer learning.
        Strictly trains ONLY on the training set and uses validation set for selection.
        """
        default_config = {
            'architecture': 'MobileNetV2 Transfer Learning',
            'img_size': 224,
            'batch_size': 32,
            'epochs': 5,
            'learning_rate': 0.001,
            'random_seed': 42,
            'train_ratio': 0.7,
            'val_ratio': 0.15,
            'test_ratio': 0.15
        }
        if config:
            default_config.update(config)
        self.config = default_config

        # Set reproducible seeds
        seed = int(self.config['random_seed'])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.status = "training"
            self.error_message = None
            self.history = {
                'epochs': [],
                'train_loss': [],
                'train_acc': [],
                'val_loss': [],
                'val_acc': []
            }
            self.total_epochs = int(self.config['epochs'])

            # 1. Dataset Scan & Split
            dm = DatasetManager()
            dm.scan_dataset()
            train_data, val_data, test_data, split_info = dm.get_splits(
                train_ratio=float(self.config['train_ratio']),
                val_ratio=float(self.config['val_ratio']),
                test_ratio=float(self.config['test_ratio']),
                random_seed=seed
            )

            # Save split info for persistence
            with open(os.path.join(RESULTS_DIR, 'split_info.json'), 'w') as f:
                json.dump(split_info, f, indent=2)

            # 2. Data Loaders
            train_tf, eval_tf = get_data_transforms(img_size=int(self.config['img_size']))
            train_ds = CustomImageDataset(train_data, transform=train_tf)
            val_ds = CustomImageDataset(val_data, transform=eval_tf)

            batch_sz = int(self.config['batch_size'])
            train_loader = DataLoader(train_ds, batch_size=batch_sz, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=batch_sz, shuffle=False, num_workers=0)

            # 3. Model, Criterion, Optimizer
            model = build_classifier_model(num_classes=2, pretrained=True).to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.classifier.parameters(), lr=float(self.config['learning_rate']))

            best_val_acc = 0.0
            best_model_path = os.path.join(RESULTS_DIR, 'best_model.pth')

            for epoch in range(1, self.total_epochs + 1):
                self.current_epoch = epoch
                
                # --- Training Phase ---
                model.train()
                running_loss = 0.0
                running_corrects = 0
                total_train = 0

                for inputs, labels in train_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    _, preds = torch.max(outputs, 1)
                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data).item()
                    total_train += inputs.size(0)

                epoch_train_loss = running_loss / max(total_train, 1)
                epoch_train_acc = (running_corrects / max(total_train, 1)) * 100.0

                # --- Validation Phase ---
                model.eval()
                val_running_loss = 0.0
                val_running_corrects = 0
                total_val = 0

                with torch.no_grad():
                    for inputs, labels in val_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)

                        _, preds = torch.max(outputs, 1)
                        val_running_loss += loss.item() * inputs.size(0)
                        val_running_corrects += torch.sum(preds == labels.data).item()
                        total_val += inputs.size(0)

                epoch_val_loss = val_running_loss / max(total_val, 1)
                epoch_val_acc = (val_running_corrects / max(total_val, 1)) * 100.0

                # Update history
                self.history['epochs'].append(epoch)
                self.history['train_loss'].append(round(epoch_train_loss, 4))
                self.history['train_acc'].append(round(epoch_train_acc, 2))
                self.history['val_loss'].append(round(epoch_val_loss, 4))
                self.history['val_acc'].append(round(epoch_val_acc, 2))

                self.progress_pct = (epoch / self.total_epochs) * 100.0

                # Checkpoint best model
                if epoch_val_acc >= best_val_acc:
                    best_val_acc = epoch_val_acc
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'class_names': dm.class_names,
                        'class_to_idx': dm.class_to_idx,
                        'config': self.config
                    }, best_model_path)

            # Save history to disk
            with open(os.path.join(RESULTS_DIR, 'training_history.json'), 'w') as f:
                json.dump({
                    'config': self.config,
                    'history': self.history
                }, f, indent=2)

            self.status = "completed"
            return self.history

        except Exception as e:
            self.status = "error"
            self.error_message = str(e)
            raise e
