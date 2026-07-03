from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from collections import Counter

DATA_DIR = Path("data/processed/spectrograms")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MAX_CLASSES = 8
BATCH_SIZE = 32
EPOCHS = 15
LR = 0.001

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

full_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

class_counts = Counter([label for _, label in full_dataset.samples])
top_class_ids = [cid for cid, _ in class_counts.most_common(MAX_CLASSES)]

selected_indices = [
    i for i, (_, label) in enumerate(full_dataset.samples)
    if label in top_class_ids
]

old_to_new = {old: new for new, old in enumerate(top_class_ids)}
class_names = [full_dataset.classes[i] for i in top_class_ids]

class RemappedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, old_to_new):
        self.dataset = dataset
        self.indices = indices
        self.old_to_new = old_to_new

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, label = self.dataset[self.indices[idx]]
        return image, self.old_to_new[label]

dataset = RemappedDataset(full_dataset, selected_indices, old_to_new)

print("Classes:")
for c in class_names:
    print("-", c)

print("Total images:", len(dataset))

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_ds, test_ds = random_split(
    dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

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

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f} | Train Acc: {train_acc:.4f}")

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        preds = outputs.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

acc = accuracy_score(all_labels, all_preds)

print("\nTest Accuracy:", acc)
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names))
print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_preds))

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "accuracy": acc
    },
    MODEL_DIR / "underwater_cnn.pth"
)

print("\nSaved model to models/underwater_cnn.pth")