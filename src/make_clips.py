from pathlib import Path
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm

RAW_DIR = Path("data/raw/watkins")
OUT_DIR = Path("data/processed/clips")

SAMPLE_RATE = 22050
CLIP_SECONDS = 3
CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

OUT_DIR.mkdir(parents=True, exist_ok=True)

audio_files = list(RAW_DIR.rglob("*.wav"))
print(f"Found {len(audio_files)} audio files")

for audio_path in tqdm(audio_files):
    species = audio_path.parent.name
    out_dir = OUT_DIR / species
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        print(f"Skipping {audio_path}: {e}")
        continue

    if len(y) < CLIP_SAMPLES:
        continue

    total_clips = len(y) // CLIP_SAMPLES

    for i in range(total_clips):
        start = i * CLIP_SAMPLES
        end = start + CLIP_SAMPLES
        clip = y[start:end]

        rms = np.sqrt(np.mean(clip ** 2))
        if rms < 0.005:
            continue

        out_file = out_dir / f"{audio_path.stem}_clip_{i}.wav"
        sf.write(out_file, clip, SAMPLE_RATE)

print("Done creating clips.")