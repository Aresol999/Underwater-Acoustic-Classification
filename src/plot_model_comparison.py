import matplotlib.pyplot as plt

models = [
    "Random Forest",
    "CNN",
    "Weighted CNN",
    "ResNet18"
]

accuracy = [
    82.60,
    86.51,
    93.72,
    93.59
]

plt.figure(figsize=(8,5))

bars = plt.bar(models, accuracy)

plt.ylabel("Accuracy (%)")
plt.title("Model Comparison")

for bar, value in zip(bars, accuracy):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        value + 0.3,
        f"{value:.2f}",
        ha="center"
    )

plt.ylim(0, 100)

plt.savefig(
    "results/model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Saved results/model_comparison.png")
