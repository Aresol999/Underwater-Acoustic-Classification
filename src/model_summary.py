import torch

models = {
    "Weighted Augmented CNN": "models/underwater_cnn_weighted_best.pth",
    "ResNet18": "models/underwater_resnet18_best.pth",
}

print("\nMODEL LEADERBOARD\n")

for name, path in models.items():
    checkpoint = torch.load(path, map_location="cpu")
    print(f"{name}: {checkpoint['accuracy']:.4f}")
    print(f"Split: {checkpoint['split']}")
    print()
