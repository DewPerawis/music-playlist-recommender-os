"""Parallel feature extraction with a disk cache, and playlist model training.

    python -m src.pipeline extract --audio-dir genres --output features.csv
    python -m src.pipeline train --input features.csv --output models/playlist_pipeline.joblib
"""

import argparse
import hashlib
import json
import os
import threading
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (AUGMENTATIONS, FEATURE_COLUMNS, SAMPLE_RATE, base_track_id,
                          classify_playlist_rule, extract_features_from_array, parse_bpm)


class FeatureCache:
    """One JSON file per item. JSON is safe to load, unlike pickle or joblib files."""

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._hits = self._misses = 0

    def _path(self, key):
        return self.cache_dir / f"{hashlib.sha256(str(key).encode('utf-8')).hexdigest()}.json"

    def get(self, key):
        """Return the saved payload, or None if it is missing or damaged."""
        try:
            payload = json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        with self._lock:
            if payload is None:
                self._misses += 1
            else:
                self._hits += 1
        return payload

    def set(self, key, payload):
        path = self._path(key)
        # Write to a temporary file first, so a crash cannot leave half a file.
        temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary, path)

    def get_or_compute(self, key, compute_fn):
        payload = self.get(key)
        if payload is None:
            payload = compute_fn()
            self.set(key, payload)
        return payload

    def stats(self):
        return {"hits": self._hits, "misses": self._misses}


def task_key(task):
    """Identify a task. For files, a changed size or date gives a new key."""
    if isinstance(task, dict) and "path" in task:
        info = os.stat(task["path"])
        return f"{task['path']}|{info.st_size}|{info.st_mtime_ns}|{task.get('genre')}"
    return json.dumps(task, sort_keys=True, default=str)


def extract_dataset_parallel(tasks, worker_fn, cache_dir=None, max_workers=None,
                             executor_type="thread"):
    """Run worker_fn on every task in a pool and return results in task order.

    Cached tasks are not run again. A task that fails is listed in "errors",
    its result is None, and it is not cached.
    """
    executors = {"thread": ThreadPoolExecutor, "process": ProcessPoolExecutor}
    if executor_type not in executors:
        raise ValueError("executor_type must be 'thread' or 'process'")

    start = time.perf_counter()
    tasks = list(tasks)
    cache = FeatureCache(cache_dir) if cache_dir else None
    results, errors, pending = [None] * len(tasks), [], []
    for index, task in enumerate(tasks):
        key = task_key(task) if cache else None
        results[index] = cache.get(key) if cache else None
        if results[index] is None:
            pending.append((index, key, task))

    if pending:
        with executors[executor_type](max_workers=max_workers) as pool:
            futures = {pool.submit(worker_fn, task): (index, key) for index, key, task in pending}
            # Save each result as soon as it is ready, so a stopped run can continue.
            for future in as_completed(futures):
                index, key = futures[future]
                try:
                    results[index] = future.result()
                except Exception as error:
                    errors.append({"index": index, "error": f"{type(error).__name__}: {error}"})
                else:
                    if cache:
                        cache.set(key, results[index])

    return {
        "results": results,
        "errors": sorted(errors, key=lambda e: e["index"]),
        "seconds": time.perf_counter() - start,
        "computed": len(pending) - len(errors),
        "cache": cache.stats() if cache else None,
    }


def extract_track(task):
    """Load one file and return feature rows for the original and 3 augmented copies."""
    import librosa

    path = Path(task["path"])
    y, sr = librosa.load(path, sr=SAMPLE_RATE)
    noise = np.random.default_rng(zlib.crc32(path.stem.encode())).standard_normal(len(y))
    versions = {
        "original": y,
        "stretch": librosa.effects.time_stretch(y, rate=0.9),
        "pitch": librosa.effects.pitch_shift(y, sr=sr, n_steps=2),
        "noise": (y + 0.005 * noise).astype(np.float32),
    }
    return [extract_features_from_array(versions[tag], sr, path.stem, task["genre"], tag)
            for tag in AUGMENTATIONS]


def find_audio_tasks(audio_dir):
    """List the files in a folder that has one subfolder per genre, as GTZAN does."""
    return [{"path": str(path), "genre": path.parent.name}
            for path in sorted(Path(audio_dir).glob("*/*"))
            if path.suffix.lower() in {".au", ".wav", ".mp3"}]


def build_training_pipeline(n_estimators=100, random_state=42):
    """Scaler and classifier in one object, so the scaler only sees training rows."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)),
    ])


def prepare_dataframe(df):
    """Return clean numeric features with a playlist label for every row."""
    df = df.copy()
    df["bpm"] = df["bpm"].map(parse_bpm)
    for column in FEATURE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    if "playlist" not in df:
        df["playlist"] = [classify_playlist_rule(row) for row in df[FEATURE_COLUMNS].to_dict("records")]
    return df


def split_rows(df, test_size=0.2, random_state=42, group_by_track=True):
    """Return (train indices, test indices, name of the strategy)."""
    if group_by_track and "filename" in df:
        groups = df["filename"].map(base_track_id)
        if groups.nunique() > 1:
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train, test = next(splitter.split(df, groups=groups))
            return train, test, "grouped by track"
    train, test = train_test_split(np.arange(len(df)), test_size=test_size, random_state=random_state)
    return train, test, "random rows"


def train_from_dataframe(df, test_size=0.2, random_state=42, group_by_track=True):
    """Train on one part of the data and score the model on the rest."""
    df = prepare_dataframe(df)
    train, test, strategy = split_rows(df, test_size, random_state, group_by_track)
    X, y = df[FEATURE_COLUMNS], df["playlist"]
    pipeline = build_training_pipeline(random_state=random_state).fit(X.iloc[train], y.iloc[train])
    predicted = pipeline.predict(X.iloc[test])
    return {
        "pipeline": pipeline,
        "accuracy": float(accuracy_score(y.iloc[test], predicted)),
        "macro_f1": float(f1_score(y.iloc[test], predicted, average="macro", zero_division=0)),
        "report": classification_report(y.iloc[test], predicted, zero_division=0),
        "train_rows": len(train),
        "test_rows": len(test),
        "split_strategy": strategy,
    }


def run_extract(args):
    tasks = find_audio_tasks(args.audio_dir)
    if not tasks:
        raise SystemExit(f"No audio files found in {args.audio_dir}/<genre>/")
    run = extract_dataset_parallel(tasks, extract_track, args.cache_dir, args.workers, args.executor)
    rows = [row for result in run["results"] if result for row in result]
    pd.DataFrame(rows, columns=["filename", "genre", *FEATURE_COLUMNS]).to_csv(args.output, index=False)
    for error in run["errors"]:
        print(f"Failed: {tasks[error['index']]['path']}: {error['error']}")
    print(f"{len(rows)} rows from {len(tasks)} files in {run['seconds']:.2f} s. "
          f"Cache: {run['cache']}. Saved: {args.output}")


def run_train(args):
    result = train_from_dataframe(pd.read_csv(args.input), test_size=args.test_size)
    print(result["report"])
    print(f"Split: {result['split_strategy']}, {result['train_rows']} train rows, "
          f"{result['test_rows']} test rows")
    print(f"Accuracy: {result['accuracy']:.4f}  Macro F1: {result['macro_f1']:.4f}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result["pipeline"], output)
    print(f"Saved: {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract audio features or train the playlist model")
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="turn audio files into a feature CSV")
    extract.add_argument("--audio-dir", required=True, help="folder with one subfolder per genre")
    extract.add_argument("--output", default="features.csv")
    extract.add_argument("--cache-dir", default="feature_cache")
    extract.add_argument("--workers", type=int, default=None)
    extract.add_argument("--executor", choices=["thread", "process"], default="thread")
    extract.set_defaults(run=run_extract)

    train = commands.add_parser("train", help="train and save the playlist model")
    train.add_argument("--input", required=True, help="feature CSV")
    train.add_argument("--output", default="models/playlist_pipeline.joblib")
    train.add_argument("--test-size", type=float, default=0.2)
    train.set_defaults(run=run_train)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
