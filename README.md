# Music Playlist Classifier

Suggests a playlist for a song from its sound. The project began as an Operating Systems course project, so its core is a parallel audio pipeline: worker pools extract features from many songs, and a disk cache keeps finished work. A Random Forest then assigns a playlist, and a Streamlit app accepts audio files or YouTube links.

## How it works

```mermaid
flowchart LR
    A[Audio files<br/>GTZAN] --> B[Worker pool]
    B <--> C[(Disk cache)]
    B --> D[4 versions per song<br/>15 features each]
    D --> E[Split by song]
    E --> F[Scaler and<br/>Random Forest]
    F --> G[Streamlit app]
```

- **Worker pool:** `ThreadPoolExecutor` by default, or `ProcessPoolExecutor` with `--executor process`. Results keep the input order, and one bad file does not stop the run.
- **Disk cache:** each finished song is saved as a JSON file, so a stopped run continues where it left off. A changed audio file is processed again.
- **Features:** tempo, average pitch (YIN), and 13 average MFCC values, computed with librosa.
- **Augmentation:** each song is also stretched, pitch-shifted, and mixed with light noise.

## Results

| Version | Test split | Test rows | Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| [Original course notebook](notebooks/FinalProject_OS.ipynb) | Random rows | 800 | 0.97 | 0.85 |
| Current code | Whole songs held out | 800 | 0.981 | 0.845 |

The second row was measured on a saved feature file from the project (1,000 GTZAN songs, 4,000 rows) that is not included here. It comes from a different extraction run than the notebook, so the two rows are not an exact before-and-after comparison. Over five other random splits, accuracy stayed between 0.976 and 0.986, while macro F1 ranged from 0.74 to 0.89 because some playlists have very few songs.

### What the scores mean

**The playlist labels are not human opinions.** They come from fixed rules on the same features the model sees. For example, a song faster than 130 BPM that is also loud enough becomes `workout`. The model is therefore relearning known rules, and the high accuracy does not show that listeners would agree with the playlists.

The rules cover 11 playlists: workout, study, chill, party, focus, dance, energetic, mood_boost, relax, ambient, and sleep. They are checked in that order, and the first match wins. The classes are very uneven: nearly half of the rows are `focus`, and `study` and `sleep` almost never appear.

### Improvements over the course notebook

- The scaler is fitted on training rows only. Before, it was fitted on all rows.
- All four versions of a song stay on the same side of the split. Before, they could be in both.
- Tempo text is parsed safely instead of with `eval()`.
- The cache uses JSON instead of pickle files.
- The app uses the same sample rate as training. Before, it used each file's own rate, which changes the features.

## Quickstart

```bash
pip install -r requirements.txt
```

### Run the tests

The tests need only NumPy, pandas, scikit-learn, and joblib.

```bash
python -m unittest discover -s tests -v
```

### Train a model

Download [GTZAN](https://www.kaggle.com/datasets/carlthome/gtzan-genre-collection), which has one folder per genre, then run:

```bash
python -m src.pipeline extract --audio-dir path/to/genres --output features.csv
python -m src.pipeline train --input features.csv --output models/playlist_pipeline.joblib
```

Extraction took about 36 minutes for 1,000 songs in the original Colab run.

### Start the app

```bash
streamlit run app.py
```

Without a trained model, the app shows a preview based on the rules. YouTube links need [FFmpeg](https://ffmpeg.org/). Only use audio you have the right to download.

| Variable | Purpose |
|---|---|
| `MODEL_PATH` | Use a model saved somewhere else |
| `FFMPEG_LOCATION` | Path to FFmpeg if it is not on `PATH` |

Load only model files you trust, because joblib files can run code when opened.

## Project structure

```
app.py                             Streamlit app
src/features.py                    Features and playlist rules
src/pipeline.py                    Worker pool, cache, and training
notebooks/FinalProject_OS.ipynb    Original course notebook
tests/                             Unit tests
```

## My role and contribution

**Perawis Buranasing (Dew)** built the project end to end: the parallel extraction and caching pipeline, the playlist rules, the Random Forest model, and the Streamlit app.

## Academic context

Operating Systems course project, Faculty of ICT, Mahidol University.
