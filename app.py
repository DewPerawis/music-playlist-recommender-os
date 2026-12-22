"""Streamlit app that suggests a playlist for an uploaded song or a YouTube link.

Usage: streamlit run app.py
"""

import os
import shutil
import tempfile
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.features import (FEATURE_COLUMNS, SAMPLE_RATE, classify_playlist_rule,
                          extract_features_from_array)

MODEL_DIR = Path(__file__).resolve().parent / "models"
CLIP_SECONDS = 30  # the training clips are 30 seconds long


def find_model_files():
    """Return the model files to load, or an empty list if there is no model."""
    custom = os.getenv("MODEL_PATH")
    if custom:
        return [Path(custom)] if Path(custom).is_file() else []
    pipeline = MODEL_DIR / "playlist_pipeline.joblib"
    if pipeline.is_file():
        return [pipeline]
    # Older version of the project: the model and scaler are separate files.
    legacy = [MODEL_DIR / "scaler.joblib", MODEL_DIR / "playlist_classifier_model.joblib"]
    return legacy if all(path.is_file() for path in legacy) else []


@st.cache_resource
def load_model(paths):
    """Load the files in order. All but the last one transform the features."""
    return [joblib.load(path) for path in paths]


def predict_playlist(model, features):
    data = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    for transformer in model[:-1]:
        data = transformer.transform(data)
    return model[-1].predict(data)[0]


def middle_clip(y, sr, seconds=CLIP_SECONDS):
    """Return the middle part of a song, or all of it if it is short."""
    length = int(seconds * sr)
    start = max(0, (len(y) - length) // 2)
    return y[start:start + length]


def download_youtube_audio(url, folder):
    """Download the audio of one video as WAV and return its path."""
    import yt_dlp

    ffmpeg = os.getenv("FFMPEG_LOCATION") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found. Install it or set FFMPEG_LOCATION.")
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(Path(folder) / "song.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "ffmpeg_location": ffmpeg,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        downloader.download([url])
    return Path(folder) / "song.wav"


def show_waveform(y, sr):
    import librosa.display
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_xlabel("Time (s)")
    st.pyplot(fig)
    plt.close(fig)


def analyze(path, model, start):
    import librosa

    y, sr = librosa.load(path, sr=SAMPLE_RATE)
    y = middle_clip(y, sr)
    row = extract_features_from_array(y, sr, Path(path).stem)
    features = {name: row[name] for name in FEATURE_COLUMNS}

    if model:
        st.subheader(f"Suggested playlist: {predict_playlist(model, features)}")
    else:
        st.subheader(f"Rule-based preview: {classify_playlist_rule(features)}")
    st.caption(f"Based on {len(y) / sr:.0f} seconds from the middle of the song.")
    st.audio(Path(path).read_bytes())
    show_waveform(y, sr)
    st.markdown("**Extracted features**")
    st.dataframe(pd.DataFrame([features]))
    st.success(f"Total processing time: {time.perf_counter() - start:.2f} seconds")


def main():
    st.title("Music Playlist Classifier")
    st.write("Upload a song or paste a YouTube link to get a playlist suggestion.")

    model_files = find_model_files()
    model = load_model(tuple(model_files)) if model_files else None
    if model is None:
        st.warning(
            "No trained model was found, so the app shows a rule-based preview. To train one, run "
            "`python -m src.pipeline train --input features.csv`, or set `MODEL_PATH` to a saved model."
        )

    source = st.radio("Source", ["Upload audio file", "YouTube URL"], horizontal=True)
    # The temporary folder is removed even when an error occurs.
    with tempfile.TemporaryDirectory() as folder:
        try:
            if source == "Upload audio file":
                upload = st.file_uploader("Song file", type=["mp3", "wav"])
                if upload:
                    start = time.perf_counter()
                    path = Path(folder) / f"song{Path(upload.name).suffix.lower()}"
                    path.write_bytes(upload.getvalue())
                    analyze(path, model, start)
            else:
                url = st.text_input("YouTube URL")
                if url:
                    start = time.perf_counter()
                    with st.spinner("Downloading..."):
                        path = download_youtube_audio(url, folder)
                    analyze(path, model, start)
        except Exception as error:
            st.error(f"Could not process this song: {error}")


if __name__ == "__main__":
    main()
