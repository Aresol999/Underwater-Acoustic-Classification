from pathlib import Path
from collections import Counter
import re
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, transforms
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_DIR = Path("data/processed/spectrograms")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MAX_CLASSES = 8
BATCH_SIZE = 32
EPOCHS = 25
LR = 0.0005
TEST_SIZE = 0.2

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

train_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomAffine(degrees=0, translate=(0.08, 0.08)),
    transforms.RandomHorizontalFlip(p=0.3),
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

base_dataset = datasets.ImageFolder(DATA_DIR)

class_counts = Counter([label for _, label in base_dataset.samples])
top_class_ids = [cid for cid, _ in class_counts.most_common(MAX_CLASSES)]

old_to_new = {old: new for new, old in enumerate(top_class_ids)}
class_names = [base_dataset.classes[i] for i in top_class_ids]

def original_recording_id(path):
    stem = Path(path).stem
    return re.sub(r"_clip_\d+$", "", stem)

selected = []
groups = []
labels = []

for i, (path, old_label) in enumerate(base_dataset.samples):
    if old_label in top_class_ids:
        selected.append(i)
        groups.append(original_recording_id(path))
        labels.append(old_to_new[old_label])

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=42
)

train_local, test_local = next(splitter.split(selected, labels, groups))

train_indices = [selected[i] for i in train_local]
test_indices = [selected[i] for i in test_local]

train_labels = [labels[i] for i in train_local]
test_labels = [labels[i] for i in test_local]

print("\nClasses:")
for c in class_names:
    print("-", c)

print("\nTrain class counts:", Counter(train_labels))
print("Test class counts:", Counter(test_labels))

class TransformSubset(Dataset):
    def __init__(self, dataset, indices, old_to_new, transform):
        self.dataset = dataset
        self.indices = indices
        self.old_to_new = old_to_new
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        path, old_label = self.dataset.samples[self.indices[idx]]
        image = self.dataset.loader(path)
        image = self.transform(image)
        label = self.old_to_new[old_label]
        return image, label

train_ds = TransformSubset(base_dataset, train_indices, old_to_new, train_transform)
test_ds = TransformSubset(base_dataset, test_indices, old_to_new, test_transform)

train_count = Counter(train_labels)
sample_weights = [1.0 / train_count[label] for label in train_labels]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

class_weight_values = []
for i in range(len(class_names)):
    class_weight_values.append(1.0 / train_count[i])

class_weights = torch.tensor(class_weight_values, dtype=torch.float32).to(device)
class_weights = class_weights / class_weights.sum() * len(class_names)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

class BetterUnderwaterCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

model = BetterUnderwaterCNN(len(class_names)).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

best_acc = 0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels_batch in train_loader:
        images = images.to(device)
        labels_batch = labels_batch.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels_batch).sum().item()
        total += labels_batch.size(0)

    train_acc = correct / total

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels_batch in test_loader:
            images = images.to(device)
            labels_batch = labels_batch.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels_batch.cpu().numpy())

    test_acc = accuracy_score(all_labels, all_preds)

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Loss: {total_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Test Acc: {test_acc:.4f}"
    )

    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "accuracy": test_acc,
                "split": "group_split_weighted_augmented"
            },
            MODEL_DIR / "underwater_cnn_weighted_best.pth"
        )

print("\nBest Test Accuracy:", best_acc)
print("\nFinal Classification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
print("\nFinal Confusion Matrix:")
print(confusion_matrix(all_labels, all_preds))
