from pathlib import Path
from collections import Counter, defaultdict
import re

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_DIR = Path("data/processed/spectrograms")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MAX_CLASSES = 8
BATCH_SIZE = 32
EPOCHS = 20
LR = 0.001
TEST_SIZE = 0.2

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

full_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

# Pick top 8 classes by number of spectrogram images
class_counts = Counter([label for _, label in full_dataset.samples])
top_class_ids = [cid for cid, _ in class_counts.most_common(MAX_CLASSES)]

old_to_new = {old: new for new, old in enumerate(top_class_ids)}
class_names = [full_dataset.classes[i] for i in top_class_ids]

selected = []
groups = []

def original_recording_id(path):
    stem = Path(path).stem
    # removes final "_clip_12" from names like train_123_clip_12
    return re.sub(r"_clip_\d+$", "", stem)

for i, (path, label) in enumerate(full_dataset.samples):
    if label in top_class_ids:
        selected.append(i)
        groups.append(original_recording_id(path))

labels = [old_to_new[full_dataset.samples[i][1]] for i in selected]

print("\nClasses:")
for c in class_names:
    print("-", c)

print("\nTotal images:", len(selected))
print("Unique original recordings:", len(set(groups)))

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=42
)

train_idx_local, test_idx_local = next(
    splitter.split(selected, labels, groups)
)

train_indices = [selected[i] for i in train_idx_local]
test_indices = [selected[i] for i in test_idx_local]

train_groups = set(groups[i] for i in train_idx_local)
test_groups = set(groups[i] for i in test_idx_local)

overlap = train_groups.intersection(test_groups)
print("Group overlap between train and test:", len(overlap))

class RemappedSubset(Dataset):
    def __init__(self, dataset, indices, old_to_new):
        self.dataset = dataset
        self.indices = indices
        self.old_to_new = old_to_new

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, old_label = self.dataset[self.indices[idx]]
        return image, self.old_to_new[old_label]

train_ds = RemappedSubset(full_dataset, train_indices, old_to_new)
test_ds = RemappedSubset(full_dataset, test_indices, old_to_new)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

class UnderwaterCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

model = UnderwaterCNN(num_classes=len(class_names)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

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
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f} | Train Acc: {train_acc:.4f}")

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

acc = accuracy_score(all_labels, all_preds)

print("\nGroup-Split Test Accuracy:", acc)
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_preds))

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "accuracy": acc,
        "split": "group_split_by_original_recording"
    },
    MODEL_DIR / "underwater_cnn_group_split.pth"
)

print("\nSaved model to models/underwater_cnn_group_split.pth")
