"""Audio features and the playlist rules. librosa is only needed for extraction."""

import re

import numpy as np

FEATURE_COLUMNS = ["bpm", "pitch"] + [f"mfcc_{i}" for i in range(13)]
AUGMENTATIONS = ["original", "stretch", "pitch", "noise"]
SAMPLE_RATE = 22050  # used for the training features, so the app must use it too

# Checked from top to bottom. The first rule that matches gives the label.
PLAYLIST_RULES = [
    ("workout", lambda r: r["bpm"] > 130 and r["mfcc_0"] > -150),
    ("study", lambda r: r["pitch"] < 120 and r["mfcc_1"] < 0),
    ("chill", lambda r: r["bpm"] < 100 and r["mfcc_2"] < 5),
    ("party", lambda r: r["mfcc_0"] > -90 and r["bpm"] > 100),
    ("focus", lambda r: r["bpm"] > 80 and r["mfcc_0"] < -100),
    ("dance", lambda r: r["mfcc_1"] > 5 and r["pitch"] > 130),
    ("energetic", lambda r: r["bpm"] > 120 and r["mfcc_3"] > 0),
    ("mood_boost", lambda r: r["pitch"] > 150 and r["mfcc_5"] < 3),
    ("relax", lambda r: r["bpm"] < 90 and r["mfcc_4"] < -2),
    ("ambient", lambda r: r["mfcc_2"] > 10 and r["pitch"] < 100),
    ("sleep", lambda r: r["bpm"] < 60 and r["mfcc_0"] < -200),
]
DEFAULT_PLAYLIST = "relax"


def parse_bpm(value):
    """Return a tempo as a float. Accepts numbers and text such as '[107.6]'."""
    if isinstance(value, str):
        value = re.sub(r"^\[\s*(.*?)\s*\]$", r"\1", value.strip())
    elif isinstance(value, (list, tuple, np.ndarray)):
        if np.size(value) != 1:
            return float("nan")
        value = np.ravel(value)[0]
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def classify_playlist_rule(row):
    """Return the playlist label for one row of features."""
    for label, matches in PLAYLIST_RULES:
        if matches(row):
            return label
    return DEFAULT_PLAYLIST


def base_track_id(filename):
    """Return the song name shared by a track and its augmented copies."""
    name = re.sub(rf"_({'|'.join(AUGMENTATIONS)})$", "", str(filename))
    return re.sub(r"\.(au|wav|mp3)$", "", name, flags=re.IGNORECASE)


def extract_features_from_array(y, sr, filename="", genre="unknown", tag="original"):
    """Return tempo, mean YIN pitch, and 13 mean MFCCs for one audio signal."""
    import librosa

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13).mean(axis=1)
    row = {
        "filename": f"{filename}_{tag}",
        "genre": genre,
        "bpm": parse_bpm(tempo),
        "pitch": float(librosa.yin(y, fmin=60, fmax=400, sr=sr).mean()),
    }
    row.update({f"mfcc_{i}": float(value) for i, value in enumerate(mfcc)})
    return row
