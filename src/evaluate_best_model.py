import torch

checkpoint = torch.load(
    "models/underwater_cnn_weighted_best.pth",
    map_location="cpu"
)

print("Saved best accuracy:", checkpoint["accuracy"])
print("Classes:")
for c in checkpoint["class_names"]:
    print("-", c)
print("Split:", checkpoint["split"])
