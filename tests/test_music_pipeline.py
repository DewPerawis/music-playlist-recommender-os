import ast
import json
import math
import py_compile
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from src import pipeline
from src.features import (AUGMENTATIONS, FEATURE_COLUMNS, PLAYLIST_RULES, base_track_id,
                          classify_playlist_rule, parse_bpm)

# Built from parts so that this file does not contain the strings itself.
FORBIDDEN = ["SN23341" + "J001185", "Cinna" + "morix", "66" + "88", "@" + "student", "9019" + "b127",
             "b22a" + "a42a", "C:\\" + "ffmpeg", "client_" + "secret", "client_" + "id",
             "drive.google" + ".com", "AI" + "za"]
TEXT_TYPES = {".py", ".md", ".txt", ".yml", ".ipynb", ".json"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "feature_cache"}


def project_files():
    return [p for p in ROOT.rglob("*")
            if p.is_file() and not SKIP_DIRS & set(p.relative_to(ROOT).parts)]


def features(**values):
    """A row that matches no rule unless values are changed."""
    row = {name: 0.0 for name in FEATURE_COLUMNS}
    row.update(bpm=110, pitch=125, mfcc_0=-95, mfcc_1=0, mfcc_2=6, mfcc_3=-1)
    row.update(values)
    return row


def synthetic_songs(songs=40, seed=0):
    """Songs with four similar rows each, as the augmentation step produces."""
    rng = np.random.default_rng(seed)
    rows = []
    for song in range(songs):
        center = {name: rng.normal(0, 10) for name in FEATURE_COLUMNS}
        center.update(bpm=rng.uniform(70, 170), pitch=rng.uniform(80, 200), mfcc_0=rng.uniform(-250, -50))
        for tag in AUGMENTATIONS:
            row = {name: value + rng.normal(0, 0.5) for name, value in center.items()}
            row["bpm"] = f"[{row['bpm']}]"
            rows.append({"filename": f"blues.{song:05d}_{tag}", "genre": "blues", **row})
    return pd.DataFrame(rows)


class FeatureTests(unittest.TestCase):
    def test_parse_bpm(self):
        for value, expected in [(107.6, 107.6), (120, 120.0), (np.float32(99.5), 99.5),
                                ("[107.6]", 107.6), ("[ 128.5 ]", 128.5), ("90", 90.0),
                                (np.array([80.0]), 80.0)]:
            with self.subTest(value=value):
                self.assertAlmostEqual(parse_bpm(value), expected)
        for value in ["fast", "[]", "[1, 2]", None, np.array([1.0, 2.0]), "__import__('os')"]:
            with self.subTest(value=value):
                self.assertTrue(math.isnan(parse_bpm(value)))

    def test_every_playlist_rule(self):
        cases = {
            "workout": features(bpm=140),
            "study": features(pitch=110, mfcc_1=-1),
            "chill": features(bpm=95, mfcc_2=4),
            "party": features(mfcc_0=-80),
            "focus": features(mfcc_0=-120),
            "dance": features(mfcc_1=6, pitch=140),
            "energetic": features(bpm=125, mfcc_3=1),
            "mood_boost": features(pitch=160, mfcc_5=2),
            "relax": features(bpm=85, mfcc_4=-3),
            "ambient": features(mfcc_2=11, pitch=90),
            "sleep": features(bpm=50, mfcc_0=-210),
        }
        self.assertEqual(list(cases), [label for label, _ in PLAYLIST_RULES])
        for label, row in cases.items():
            with self.subTest(label=label):
                self.assertEqual(classify_playlist_rule(row), label)

    def test_default_and_rule_order(self):
        self.assertEqual(classify_playlist_rule(features()), "relax")
        self.assertEqual(classify_playlist_rule(features(bpm=140, mfcc_0=-80)), "workout")

    def test_base_track_id(self):
        for name in ["blues.00001", *(f"blues.00001_{tag}" for tag in AUGMENTATIONS), "blues.00001.au",
                     "blues.00001.au_stretch"]:
            with self.subTest(name=name):
                self.assertEqual(base_track_id(name), "blues.00001")
        self.assertEqual(base_track_id("high_pitch_song"), "high_pitch_song")


class CacheAndPoolTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.calls = []

    def worker(self, task):
        self.calls.append((task["id"], threading.current_thread().name))
        if task.get("fail"):
            raise ValueError("bad file")
        return {"square": task["id"] ** 2}

    def test_cache_get_or_compute(self):
        cache = pipeline.FeatureCache(self.folder)
        self.assertEqual(cache.get_or_compute("a", lambda: {"x": 1}), {"x": 1})
        self.assertEqual(cache.get_or_compute("a", lambda: self.fail("not cached")), {"x": 1})
        self.assertEqual(cache.stats(), {"hits": 1, "misses": 1})

    def test_damaged_cache_file_is_a_miss(self):
        cache = pipeline.FeatureCache(self.folder)
        cache.set("a", {"x": 1})
        next(self.folder.glob("*.json")).write_text("{broken")
        self.assertIsNone(cache.get("a"))

    def test_second_run_uses_only_the_cache(self):
        tasks = [{"id": i} for i in range(20)]
        expected = [{"square": i ** 2} for i in range(20)]
        first = pipeline.extract_dataset_parallel(tasks, self.worker, self.folder, max_workers=4)
        self.assertEqual(first["results"], expected)
        self.assertEqual(first["cache"], {"hits": 0, "misses": 20})
        self.assertNotIn(threading.current_thread().name, {name for _, name in self.calls})

        self.calls.clear()
        second = pipeline.extract_dataset_parallel(tasks, self.worker, self.folder, max_workers=4)
        self.assertEqual(second["results"], expected)
        self.assertEqual(second["cache"], {"hits": 20, "misses": 0})
        self.assertEqual((self.calls, second["computed"]), ([], 0))

    def test_failed_task_is_reported_and_not_cached(self):
        tasks = [{"id": 1}, {"id": 2, "fail": True}, {"id": 3}]
        for _ in range(2):
            run = pipeline.extract_dataset_parallel(tasks, self.worker, self.folder)
            self.assertEqual(run["results"], [{"square": 1}, None, {"square": 9}])
            self.assertEqual(run["errors"], [{"index": 1, "error": "ValueError: bad file"}])
        self.assertEqual(run["cache"], {"hits": 2, "misses": 1})

    def test_process_pool(self):
        run = pipeline.extract_dataset_parallel([-3, 1, -2], abs, max_workers=2, executor_type="process")
        self.assertEqual((run["results"], run["cache"]), ([3, 1, 2], None))
        with self.assertRaises(ValueError):
            pipeline.extract_dataset_parallel([1], abs, executor_type="other")

    def test_changed_audio_file_gets_a_new_key(self):
        path = self.folder / "rock" / "a.wav"
        path.parent.mkdir()
        path.write_bytes(b"1")
        (path.parent / "notes.txt").write_text("not audio")
        task, = pipeline.find_audio_tasks(self.folder)
        self.assertEqual(task, {"path": str(path), "genre": "rock"})
        before = pipeline.task_key(task)
        path.write_bytes(b"12")
        self.assertNotEqual(pipeline.task_key(task), before)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic_songs()
        cls.result = pipeline.train_from_dataframe(cls.data)

    def test_versions_of_a_song_stay_together(self):
        df = pipeline.prepare_dataframe(self.data)
        train, test, strategy = pipeline.split_rows(df)
        songs = df["filename"].map(base_track_id)
        self.assertEqual(strategy, "grouped by track")
        self.assertFalse(set(songs.iloc[train]) & set(songs.iloc[test]))
        self.assertEqual((len(train), len(test)), (128, 32))

        train, test, strategy = pipeline.split_rows(df, group_by_track=False)
        self.assertEqual(strategy, "random rows")
        self.assertTrue(set(songs.iloc[train]) & set(songs.iloc[test]))

    def test_scaler_is_fitted_on_training_rows_only(self):
        steps = self.result["pipeline"].named_steps
        self.assertEqual([type(step).__name__ for step in steps.values()],
                         ["StandardScaler", "RandomForestClassifier"])
        df = pipeline.prepare_dataframe(self.data)
        train, _, _ = pipeline.split_rows(df)
        np.testing.assert_allclose(steps["scaler"].mean_, df[FEATURE_COLUMNS].iloc[train].mean())
        self.assertEqual(steps["scaler"].n_samples_seen_, self.result["train_rows"])

    def test_prediction_and_scores(self):
        new_song = pd.DataFrame([features(bpm=150)], columns=FEATURE_COLUMNS)
        self.assertIn(self.result["pipeline"].predict(new_song)[0], {label for label, _ in PLAYLIST_RULES})
        for name in ("accuracy", "macro_f1"):
            self.assertTrue(0 <= self.result[name] <= 1)

    def test_incomplete_rows_are_dropped_and_labels_are_kept(self):
        data = self.data.head(4).assign(playlist=["a", "b", "c", "d"])
        data.loc[1, "bpm"] = "unknown"
        self.assertEqual(list(pipeline.prepare_dataframe(data)["playlist"]), ["a", "c", "d"])

    def test_train_command_saves_a_working_model(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "in.csv", Path(folder) / "models" / "model.joblib"
            self.data.to_csv(source, index=False)
            pipeline.main(["train", "--input", str(source), "--output", str(output)])
            self.assertEqual(len(joblib.load(output).predict(pd.DataFrame([features()], columns=FEATURE_COLUMNS))), 1)


class RepositoryTests(unittest.TestCase):
    def test_python_files_compile(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ["app.py", "src/features.py", "src/pipeline.py"]:
                py_compile.compile(str(ROOT / name), cfile=str(Path(folder) / "out.pyc"), doraise=True)

    def test_no_eval_in_the_code(self):
        for name in ["app.py", "src/features.py", "src/pipeline.py"]:
            tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
            calls = {node.func.id for node in ast.walk(tree)
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
            self.assertFalse(calls & {"eval", "exec"}, name)

    def test_notebook_is_valid(self):
        notebook = json.loads((ROOT / "notebooks/FinalProject_OS.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        self.assertIn("src/pipeline.py", "".join(notebook["cells"][0]["source"]))

    def test_no_personal_data_or_secrets(self):
        for path in project_files():
            if path.suffix in TEXT_TYPES or path.name == ".gitignore":
                text = path.read_text(encoding="utf-8").lower()
                for value in FORBIDDEN:
                    with self.subTest(file=str(path.relative_to(ROOT))):
                        self.assertFalse(value.lower() in text, "forbidden text found")


if __name__ == "__main__":
    unittest.main()
