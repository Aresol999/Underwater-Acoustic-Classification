from pathlib import Path
import numpy as np
import librosa
import joblib
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_DIR = Path("data/processed/clips")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

MAX_CLASSES = 8          # Train on the 8 largest classes first
MIN_CLIPS = 10

# -----------------------------------------------------
# Select species
# -----------------------------------------------------

species_dirs = [
    p for p in DATA_DIR.iterdir()
    if p.is_dir() and len(list(p.glob("*.wav"))) >= MIN_CLIPS
]

species_dirs = sorted(
    species_dirs,
    key=lambda p: len(list(p.glob("*.wav"))),
    reverse=True
)

species_dirs = species_dirs[:MAX_CLASSES]

class_names = [p.name for p in species_dirs]

print("\nClasses:")
for c in class_names:
    print(c)

# -----------------------------------------------------
# Feature Extraction
# -----------------------------------------------------

def extract_features(audio_path):

    y, sr = librosa.load(audio_path, sr=22050)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

    delta = librosa.feature.delta(mfcc)

    delta2 = librosa.feature.delta(mfcc, order=2)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

    zcr = librosa.feature.zero_crossing_rate(y)

    rms = librosa.feature.rms(y=y)

    features = np.concatenate([

        mfcc.mean(axis=1),
        mfcc.std(axis=1),

        delta.mean(axis=1),

        delta2.mean(axis=1),

        centroid.mean(axis=1),

        bandwidth.mean(axis=1),

        rolloff.mean(axis=1),

        zcr.mean(axis=1),

        rms.mean(axis=1)

    ])

    return features

# -----------------------------------------------------
# Build Dataset
# -----------------------------------------------------

X = []
Y = []

for label, species in enumerate(species_dirs):

    files = list(species.glob("*.wav"))

    print(f"\n{species.name}: {len(files)} clips")

    for file in tqdm(files):

        try:

            feat = extract_features(file)

            X.append(feat)

            Y.append(label)

        except Exception as e:

            print(file, e)

X = np.array(X)
Y = np.array(Y)

print("\nDataset Shape:", X.shape)

# -----------------------------------------------------
# Train/Test
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,
    Y,

    test_size=0.2,

    stratify=Y,

    random_state=42

)

# -----------------------------------------------------
# Random Forest
# -----------------------------------------------------

model = make_pipeline(

    StandardScaler(),

    RandomForestClassifier(

        n_estimators=500,

        random_state=42,

        class_weight="balanced"

    )

)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\nAccuracy")

print(accuracy_score(y_test, pred))

print("\nClassification Report")

print(classification_report(

    y_test,

    pred,

    target_names=class_names

))

print("\nConfusion Matrix")

print(confusion_matrix(

    y_test,

    pred

))

joblib.dump(

    {

        "model": model,

        "class_names": class_names

    },

    MODEL_DIR/"baseline_random_forest.joblib"

)

print("\nSaved model.")
