import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

def get_data_transforms(img_size=224):
    """
    Returns train and val/test image transformation pipelines.
    Data augmentation is strictly applied ONLY to the training pipeline.
    """
    train_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, eval_transform


class CustomImageDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for handling (image_path, label) pairs safely."""
    def __init__(self, data_list, transform=None):
        self.data_list = data_list
        self.transform = transform

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        img_path, label = self.data_list[idx]
        try:
            with Image.open(img_path) as img:
                image = img.convert('RGB')
        except Exception as e:
            # Fallback black image if reading fails
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)


def build_classifier_model(num_classes=2, pretrained=True, dropout=0.3):
    """
    Creates a Transfer Learning model using MobileNetV2 architecture.
    Fine-tunes the top classification head for Bike vs Car binary classification.
    """
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    # Freeze feature extractor layers for fast transfer learning fine-tuning
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(128, num_classes)
    )
    return model
