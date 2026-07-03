from pathlib import Path
import sys
import torch
import torch.nn as nn
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
from PIL import Image

MODEL_PATH = Path("models/underwater_cnn_weighted_best.pth")
SAMPLE_RATE = 22050
CLIP_SECONDS = 3
CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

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

def make_spectrogram_image(y, sr):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=128
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    temp_path = Path("temp_prediction_spectrogram.png")

    plt.figure(figsize=(3, 3))
    librosa.display.specshow(mel_db, sr=sr, cmap="magma")
    plt.axis("off")
    plt.savefig(temp_path, bbox_inches="tight", pad_inches=0)
    plt.close()

    return temp_path

def predict_file(wav_path):
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint["class_names"]

    model = BetterUnderwaterCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])

    y, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)

    if len(y) < CLIP_SAMPLES:
        print("Audio is shorter than 3 seconds. Padding it.")
        y = np.pad(y, (0, CLIP_SAMPLES - len(y)))

    total_clips = len(y) // CLIP_SAMPLES

    clip_predictions = []

    for i in range(total_clips):
        clip = y[i * CLIP_SAMPLES:(i + 1) * CLIP_SAMPLES]

        spec_path = make_spectrogram_image(clip, SAMPLE_RATE)

        image = Image.open(spec_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image)
            probs = torch.softmax(output, dim=1)[0]

        pred_idx = torch.argmax(probs).item()
        confidence = probs[pred_idx].item()

        clip_predictions.append((class_names[pred_idx], confidence))

        print(f"Clip {i}: {class_names[pred_idx]} ({confidence:.2%})")

    final_class = max(
        set([p[0] for p in clip_predictions]),
        key=[p[0] for p in clip_predictions].count
    )

    print("\nFinal Prediction:", final_class)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/predict_wav.py path/to/audio.wav")
        sys.exit(1)

    predict_file(sys.argv[1])
