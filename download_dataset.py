from pathlib import Path
from datasets import load_dataset, Audio
from tqdm import tqdm
import re

OUT_DIR = Path("data/raw/watkins")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def safe_name(text):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(text))

print("Downloading dataset...")
dataset = load_dataset("confit/wmms-parquet")

# Important: prevent Hugging Face from decoding audio
dataset = dataset.cast_column("audio", Audio(decode=False))

print(dataset)

for split_name, split_data in dataset.items():
    print(f"Processing split: {split_name}")

    for i in tqdm(range(len(split_data))):
        row = split_data[i]

        species = safe_name(row.get("species", "unknown"))
        audio = row["audio"]

        species_dir = OUT_DIR / species
        species_dir.mkdir(parents=True, exist_ok=True)

        audio_bytes = audio["bytes"]

        out_path = species_dir / f"{split_name}_{i}.wav"

        with open(out_path, "wb") as f:
            f.write(audio_bytes)

print("Done.")
print(f"Saved files to {OUT_DIR}")