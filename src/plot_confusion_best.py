from pathlib import Path
from collections import Counter
import re

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt

DATA_DIR = Path("data/processed/spectrograms")
MODEL_PATH = Path("models/underwater_cnn_weighted_best.pth")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

MAX_CLASSES = 8
BATCH_SIZE = 32
TEST_SIZE = 0.2

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

checkpoint = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint["class_names"]

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

base_dataset = datasets.ImageFolder(DATA_DIR)

class_counts = Counter([label for _, label in base_dataset.samples])
top_class_ids = [cid for cid, _ in class_counts.most_common(MAX_CLASSES)]
old_to_new = {old: new for new, old in enumerate(top_class_ids)}

def original_recording_id(path):
    stem = Path(path).stem
    return re.sub(r"_clip_\d+$", "", stem)

selected, groups, labels = [], [], []

for i, (path, old_label) in enumerate(base_dataset.samples):
    if old_label in top_class_ids:
        selected.append(i)
        groups.append(original_recording_id(path))
        labels.append(old_to_new[old_label])

splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=42)
_, test_local = next(splitter.split(selected, labels, groups))
test_indices = [selected[i] for i in test_local]

class TestDataset(Dataset):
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

test_ds = TestDataset(base_dataset, test_indices, old_to_new, transform)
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
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels_batch in test_loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels_batch.numpy())

cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap="Blues", xticks_rotation=45, values_format="d")
plt.title("Confusion Matrix - Weighted CNN")
plt.tight_layout()
plt.savefig("results/confusion_matrix_weighted_cnn.png", dpi=600, bbox_inches="tight")
plt.show()

report = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0)

with open("results/classification_report_weighted_cnn.txt", "w") as f:
    f.write(report)

print(report)
print("Saved results/confusion_matrix_weighted_cnn.png")
print("Saved results/classification_report_weighted_cnn.txt")
