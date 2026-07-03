from pathlib import Path
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

CLIP_DIR = Path("data/processed/clips")
OUT_DIR = Path("data/processed/spectrograms")

OUT_DIR.mkdir(parents=True, exist_ok=True)

species_dirs = [p for p in CLIP_DIR.iterdir() if p.is_dir()]

for species in species_dirs:

    out_species = OUT_DIR / species.name
    out_species.mkdir(parents=True, exist_ok=True)

    files = list(species.glob("*.wav"))

    print(f"{species.name}: {len(files)}")

    for wav in tqdm(files):

        try:

            y, sr = librosa.load(wav, sr=22050)

            mel = librosa.feature.melspectrogram(
                y=y,
                sr=sr,
                n_fft=2048,
                hop_length=512,
                n_mels=128
            )

            mel_db = librosa.power_to_db(mel, ref=np.max)

            plt.figure(figsize=(3,3))

            librosa.display.specshow(
                mel_db,
                sr=sr,
                cmap="magma"
            )

            plt.axis("off")

            outfile = out_species / (wav.stem + ".png")

            plt.savefig(
                outfile,
                bbox_inches="tight",
                pad_inches=0
            )

            plt.close()

        except Exception:
            continue

print("Finished.")
