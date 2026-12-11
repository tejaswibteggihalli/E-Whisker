"""Software checks with synthetic fixtures; these do not measure real whisker accuracy."""
import json
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import core


def fixture(label, seed, n=1024):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    if label == "idle":
        x = rng.normal(0, 2, (n, 3))
    elif label == "cardboard":
        x = 40*np.sin(t[:, None]*np.array([.13, .18, .22])) + rng.normal(0, 4, (n, 3))
    else:
        x = rng.normal(0, 100, (n, 3))
    a = np.rint(1800+x).astype(int)
    base = time.monotonic_ns()
    return [(base+i*1000000, i, i*1000, *map(int, a[i])) for i in range(n)]


class WorkflowTests(unittest.TestCase):
    def test_peak_preserving_display_and_capped_training_windows(self):
        from waveforms import peak_indices
        from training import limited_windows,grouped_trials
        signal=np.zeros(1000);signal[101]=987;signal[765]=-654
        ids=peak_indices(signal,20)
        self.assertIn(101,ids);self.assertIn(765,ids)
        self.assertTrue(np.all(np.diff(ids)>0))
        self.assertLessEqual(len(ids),80)
        windows=np.arange(100)[:,None]
        selected=limited_windows(windows).ravel()
        self.assertEqual(len(selected),8)
        self.assertTrue(np.all(selected%4==0))
        metas=[dict(label="sandpaper",session="one_block",created_utc=str(i).zfill(3),path=Path(f"s{i}.csv")) for i in range(30)]
        grouped=grouped_trials(metas)
        self.assertEqual(len({m["split_group"] for m in grouped}),5)

    def test_estimator_columns_map_to_correct_materials(self):
        classes=np.array(["cardboard","idle","sandpaper"])
        probabilities=np.array([.1,.2,.7])
        self.assertEqual(core.class_scores(probabilities,classes),{"idle":.2,"sandpaper":.7,"cardboard":.1})
        decision=core.Decision()
        for _ in range(core.STREAK):
            label=decision.update(probabilities,classes)
        self.assertEqual(label,"sandpaper")
        with self.assertRaisesRegex(ValueError,"Invalid classifier scores"):
            core.class_scores([.8,.8,.8],classes)

    def test_biased_settings_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/"training_settings.json").write_text(json.dumps({"class_multipliers":{"cardboard":2}}))
            with self.assertRaisesRegex(ValueError,"equal class weights"):
                core.train(folder)

    def test_cardboard_class_mapping_rejects_retired_label(self):
        self.assertEqual(core.KEYS, {"h": "idle", "j": "sandpaper", "k": "cardboard"})
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Invalid label"):
                core.save_recording(folder, fixture("cardboard", 8), "pa"+"per", "train", "retired", "")
            with self.assertRaisesRegex(ValueError, "Invalid label"):
                core.save_recording(folder, fixture("cardboard", 8), "cl"+"oth", "train", "retired", "")

    def test_reader_preserves_fragmented_serial_lines(self):
        from dashboard import Reader
        class Connection:
            def __init__(self, *args, **kwargs):
                self.chunks = iter([b"W1:17", b"00\tW2:1800\tW3:1900", b"\n1701,1801", b",1901\n"])
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def reset_input_buffer(self):
                pass
            def set_buffer_size(self, **kwargs):
                pass
            @property
            def in_waiting(self):
                return 32
            def read(self, size):
                try:
                    return next(self.chunks)
                except StopIteration:
                    raise EOFError("fixture completed")
        with patch("dashboard.serial.Serial", Connection):
            reader = Reader("fixture", 921600)
            reader.thread.join(timeout=2)
        self.assertFalse(reader.thread.is_alive())
        self.assertEqual(reader.bad, 0)
        self.assertEqual(reader.dropped, 0)
        self.assertEqual(reader.queue.get_nowait()[-3:], (1700, 1800, 1900))
        self.assertEqual(reader.queue.get_nowait()[-3:], (1701, 1801, 1901))

    def test_protocols_and_reject_bad_data(self):
        self.assertEqual(core.parse_line("W1:100\tW2:200\tW3:300\tZERO:0\tMAX:2500"), (None, None, 100, 200, 300))
        self.assertEqual(core.parse_line("100,200,300"), (None, None, 100, 200, 300))
        self.assertEqual(core.parse_line("7000,100,200,300"), (None, 7000, 100, 200, 300))
        self.assertEqual(core.parse_line("7,7000,100,200,300"), (7, 7000, 100, 200, 300))
        for text in ("booting", "W1:1 W2:2", "0,2,5000", "nan,2,3", "1,-1,2,3"):
            self.assertIsNone(core.parse_line(text))
        self.assertIsNone(core.parse_line("W1:"+"7"*5000+" W2:100 W3:100"))

    def test_legacy_pickle_model_is_never_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            model_path=Path(folder)/"models"/"legacy"/"forest.joblib"
            model_path.parent.mkdir(parents=True)
            model_path.write_bytes(b"not a safe model")
            (Path(folder)/"latest_model.txt").write_text(str(model_path))
            with self.assertRaisesRegex(ValueError,"non-executable"):
                core.load_latest(folder)

    def test_feature_stability_and_dc_invariance(self):
        raw = np.array([r[-3:] for r in fixture("cardboard", 3)[:core.WINDOW]])
        f = core.features(raw)
        self.assertEqual(len(f), 42)
        np.testing.assert_allclose(f, core.features(raw+100))
        self.assertTrue(np.isfinite(core.features(np.ones((core.WINDOW, 3)))).all())

    def test_consecutive_acquisition_blocks_never_cross_split(self):
        trials = []
        for label in core.LABELS:
            for i in range(100):
                meta = dict(label=label, path=Path(f"{label}_{i:03d}.csv"))
                if label == "idle" and i >= 10:
                    meta["split_group"] = f"idle_block_{(i-10)//18}"
                trials.append(meta)
        fitting, validation = core.split_training_trials(trials)
        fit_groups = {m.get("split_group", m["path"].name) for m in fitting}
        val_groups = {m.get("split_group", m["path"].name) for m in validation}
        self.assertFalse(fit_groups & val_groups)
        for label in core.LABELS:
            self.assertEqual(sum(m["label"] == label for m in validation), 20)
            self.assertEqual(sum(m["label"] == label for m in fitting), 80)

    def test_bad_trials_are_retained_but_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = fixture("cardboard", 4)
            rows[20] = (*rows[20][:-1], 4095)
            path, meta = core.save_recording(folder, rows, "cardboard", "train", "one", "")
            self.assertTrue(path.exists())
            self.assertFalse(meta["usable"])
            self.assertEqual(core.recordings(folder, "train"), [])
            rows = fixture("cardboard", 5)
            rows[20] = (rows[20][0], 25, *rows[20][2:])
            with self.assertRaisesRegex(ValueError, "Sequence"):
                core.inspect_recording(rows)
            with self.assertRaisesRegex(ValueError, "Too short"):
                core.inspect_recording(rows[:20])

    def test_wraparound_and_decision(self):
        rows = fixture("idle", 2)
        rows = [(h, (s+2**32-50) % 2**32, (u+2**32-50000) % 2**32, *v) for h,s,u,*v in rows]
        _, quality = core.inspect_recording(rows)
        self.assertAlmostEqual(quality["sample_hz"], 1000)
        d = core.Decision()
        self.assertEqual([d.update([.9,.05,.05], core.LABELS) for _ in range(3)], ["settling", "settling", "idle"])
        d = core.Decision()
        d.accepted = None
        self.assertEqual(d.update([.34,.33,.33], core.LABELS), "uncertain")
        self.assertEqual(d.update([.05,.9,.05], core.LABELS), "settling")

    def test_idle_low_confidence_and_material_hysteresis(self):
        classes = np.array(["cardboard", "idle", "sandpaper"])
        d = core.Decision()
        self.assertEqual(d.update([.30, .34, .36], classes), "idle")
        d = core.Decision()
        self.assertEqual(
            [d.update([.25, .40, .35], classes) for _ in range(3)],
            ["settling", "settling", "idle"])
        self.assertEqual(d.update([.30, .34, .36], classes), "idle")
        d = core.Decision()
        self.assertEqual(d.update([.05, .90, .05], classes), "settling")
        self.assertEqual(d.update([.05, .90, .05], classes), "settling")
        self.assertEqual(d.update([.05, .90, .05], classes), "idle")

    def test_training_heldout_evaluation_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            for c, label in enumerate(core.LABELS):
                for i in range(5):
                    length={"idle":2048,"sandpaper":1024,"cardboard":768}[label]
                    core.save_recording(folder, fixture(label, c*100+i,n=length), label, "train", "training", "synthetic test fixture")
            bundle = core.train(folder)
            self.assertFalse(bundle["sample_weight_used"])
            self.assertFalse(bundle["class_weight_used"])
            self.assertIsNone(bundle["model"].class_weight)
            self.assertEqual(core.train(folder)["model_id"],bundle["model_id"])
            self.assertFalse(set(bundle["fitting_files"]) & set(bundle["validation_files"]))
            self.assertEqual(len(bundle["validation_files"]), 3)
            self.assertEqual(len(bundle["fitting_files"]), 12)
            loaded=core.load_latest(folder)
            self.assertEqual(loaded["model_id"], bundle["model_id"])
            np.testing.assert_allclose(
                loaded["model"].predict_proba(core.load_trial(core.recordings(folder,"train")[0])),
                bundle["model"].predict_proba(core.load_trial(core.recordings(folder,"train")[0])),
                rtol=1e-12,atol=1e-12)
            self.assertFalse(Path((Path(folder)/"latest_model.txt").read_text()).is_absolute())
            moved=Path(folder).with_name(Path(folder).name+"_moved")
            Path(folder).rename(moved)
            try:
                self.assertEqual(core.load_latest(moved)["model_id"],bundle["model_id"])
            finally:
                moved.rename(Path(folder))
            self.assertEqual(bundle["class_multipliers"],{label:1 for label in core.LABELS})
            for c, label in enumerate(core.LABELS):
                core.save_recording(folder, fixture(label, c*100+90), label, "test", "testing", "synthetic test fixture")
            report, path = core.test_model(folder, bundle)
            self.assertEqual(report["recordings"], 3)
            self.assertTrue(all(v["trials"] == 1 for v in report["per_class_recording_accuracy"].values()))
            with self.assertRaisesRegex(ValueError, "campaign has test data"):
                core.train(folder)
            self.assertEqual(sum(sum(r) for r in report["confusion_matrix"]), 3)
            self.assertEqual(json.loads(path.read_text())["model_id"], bundle["model_id"])
            # A corrupt or edited raw file is never silently accepted.
            meta = core.recordings(folder, "test")[0]
            meta["path"].write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                core.load_trial(meta)
            current = core.load_latest(folder)
            model_path = Path(folder)/Path((Path(folder)/"latest_model.txt").read_text())
            lock = dict(model_id=current["model_id"], model_relative_path=model_path.relative_to(Path(folder).resolve()).as_posix(),
                        sha256=core.hashlib.sha256(model_path.read_bytes()).hexdigest())
            (Path(folder)/"permanent_model.json").write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, "Permanent model is locked"):
                core.train(folder)
            (Path(folder)/"latest_model.txt").write_text("ignored_pointer")
            self.assertEqual(core.load_latest(folder)["model_id"], current["model_id"])
            with model_path.open("ab") as f:
                f.write(b"altered")
            with self.assertRaisesRegex(ValueError, "Permanent model content changed"):
                core.load_latest(folder)

    def test_dashboard_recording_key_boundaries(self):
        import tkinter as tk
        from dashboard import Dashboard
        with tempfile.TemporaryDirectory() as folder:
            root = tk.Tk()
            root.withdraw()
            app = Dashboard(root, folder)
            # Fake incoming acquisition messages, without opening a hardware port.
            class FakeReader:
                import queue
                queue = queue.Queue()
                bad = dropped = 0
                error = None
            app.reader = FakeReader()
            app.last_sample = time.monotonic_ns()
            app.key_down(SimpleNamespace(keysym="j"))
            self.assertIsNotNone(app.recording)
            rows = fixture("sandpaper", 5)
            for row in rows:
                app.reader.queue.put(row)
            with patch.object(app, "predict") as predict:
                app.finish_recording(cutoff=rows[-1][0]+1)
                predict.assert_called_once()
            self.assertEqual(core.counts(folder, "train")["sandpaper"], 1)
            self.assertIsNone(app.recording)
            app.class_text.set("CARDBOARD")
            app.prob_text.set("cardboard: 99%")
            app.last_sample=time.monotonic_ns()-1_000_000_000
            app.tick()
            self.assertEqual(app.class_text.get(),"SENSOR DATA STALE")
            self.assertNotIn("99%",app.prob_text.get())
            self.assertEqual(len(app.window),0)
            self.assertGreater(len(app.samples),0)
            app.waveform_view.draw(app.samples,app.sample_times)
            app.waveform_view.toggle_pause()
            app.waveform_view.draw(app.samples,app.sample_times)
            self.assertIn("DISPLAY PAUSED",app.waveform_view.caption.get())
            app.waveform_view.toggle_pause()
            app.guided = True
            with patch("dashboard.counts", return_value={label: 30 for label in core.LABELS}), patch.object(app, "start_train") as start_train:
                app.checkpoint()
                start_train.assert_called_once()
            app.model = {"model_id": "software-test-only"}
            with patch("dashboard.counts", return_value={label: 30 for label in core.LABELS}), patch.object(app, "start_test") as start_test:
                app.checkpoint()
                app.checkpoint()
                start_test.assert_called_once()
            app.reader = None
            app.close()

if __name__ == "__main__":
    unittest.main(verbosity=2)
