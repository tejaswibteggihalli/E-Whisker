"""Local desktop dashboard. Run: python dashboard.py"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import serial
from serial.tools import list_ports

from core import (LABELS, KEYS, WINDOW, STRIDE, Decision, class_scores, counts,
                  features, load_latest, parse_line, recordings, save_recording,
                  test_model, train)
from ui import BG, PANEL, TEXT, MUTED, COLORS, build_dashboard


class Reader:
    def __init__(self, port, baud):
        self.queue = queue.Queue(maxsize=20000)
        self.stop = threading.Event()
        self.bad = self.dropped = 0
        self.error = None
        self.port, self.baud = port, baud
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        try:
            with serial.Serial(self.port, self.baud, timeout=.1) as connection:
                if hasattr(connection, "set_buffer_size"):
                    connection.set_buffer_size(rx_size=1024*1024)
                connection.reset_input_buffer()
                pending = bytearray()
                while not self.stop.is_set():
                    chunk = connection.read(max(1, min(connection.in_waiting, 65536)))
                    if not chunk:
                        continue
                    pending.extend(chunk)
                    # A read timeout is not a malformed frame. Retain partial lines
                    # between reads and parse complete frames in batches.
                    lines = pending.split(b"\n")
                    pending = bytearray(lines.pop())
                    if len(pending) > 4096:
                        self.bad += 1
                        pending.clear()
                    for line in lines:
                        parsed = parse_line(line.decode("ascii", errors="replace"))
                        if parsed is None:
                            self.bad += 1
                            continue
                        row = (time.monotonic_ns(), *parsed)
                        try:
                            self.queue.put_nowait(row)
                        except queue.Full:
                            self.dropped += 1
        except Exception as e:
            self.error = str(e)


class Dashboard:
    def __init__(self, root, data, guided=False, training_target=30):
        self.root, self.data = root, Path(data).resolve()
        self.data.mkdir(parents=True, exist_ok=True)
        self.reader = None
        self.samples = deque(maxlen=60000)
        self.sample_times = deque(maxlen=60000)
        self.window = deque(maxlen=WINDOW)
        self.since_prediction = 0
        self.last_sample = 0
        self.previous = None
        self.total_samples = 0
        self.dropped_seen = self.bad_seen = 0
        self.recording = None
        self.release_job = None
        self.decision = Decision()
        self.results = queue.Queue()
        self.busy = False
        self.locked = (self.data/"permanent_model.json").exists()
        self.guided = guided and not self.locked
        self.training_target = training_target
        self.guided_test_done = False
        self.last_checkpoint = 0
        self.model = load_latest(self.data)
        self.session = tk.StringVar(value=datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.notes = tk.StringVar(value="")
        self.phase = tk.StringVar(value="train")
        if (self.guided or self.locked) and self.model:
            self.phase.set("test")
        self.port = tk.StringVar()
        self.baud = tk.StringVar(value="921600")
        self.status = tk.StringVar(value="Connect your ESP32 to start. Close Arduino Serial Plotter first.")
        self.record_status = tk.StringVar(value="No recording • hold H / J / K while this window has focus")
        self.class_text = tk.StringVar(value="WAITING FOR SENSOR")
        self.count_text = tk.StringVar()
        self.prob_text = tk.StringVar(value="No model trained yet")
        self.health = tk.StringVar(value="No readings")
        self.build_ui()
        self.refresh_ports()
        self.refresh_counts()
        root.bind("<KeyPress>", self.key_down)
        root.bind("<KeyRelease>", self.key_up)
        root.bind("<FocusOut>", lambda event: root.after(60, self.check_focus))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(20, self.tick)
        root.after(100, self.draw)

    def build_ui(self):
        build_dashboard(self)

    def log(self, message):
        self.output.insert("end", message+"\n")
        self.output.see("end")

    def refresh_ports(self):
        ports = list(list_ports.comports())
        self.port_box["values"] = [p.device for p in ports]
        if ports and self.port.get() not in [p.device for p in ports]:
            self.port.set(ports[0].device)
        self.status.set(" · ".join(f"{p.device}: {p.description}" for p in ports) if ports else "No serial ports found. Attach ESP32, then Refresh ports.")

    def connect(self):
        if self.reader:
            self.finish_recording("Disconnected during recording")
            self.reader.stop.set()
            self.reader = None
            self.reset_stream()
            self.connect_button.configure(text="Connect")
            self.status.set("Disconnected")
            return
        try:
            baud = int(self.baud.get())
            if not self.port.get() or baud <= 0:
                raise ValueError("Choose a serial port and positive baud rate")
            self.reader = Reader(self.port.get(), baud)
            self.dropped_seen = self.bad_seen = 0
            self.total_samples = 0
            self.reset_stream()
            self.connect_button.configure(text="Disconnect")
            self.status.set("Opening serial port. ESP32 may restart; wait for fresh waveforms before recording.")
        except Exception as e:
            messagebox.showerror("Connection", str(e))

    def reset_stream(self):
        self.samples.clear()
        self.sample_times.clear()
        self.previous = None
        self.last_sample = 0
        self.clear_prediction("WAITING FOR SENSOR")

    def clear_prediction(self, reason):
        self.window.clear()
        self.since_prediction = 0
        self.decision = Decision()
        self.class_text.set(reason)
        self.class_label.configure(fg=MUTED,font=("Segoe UI",14,"bold"),height=2)
        self.prob_text.set("Waiting for a full fresh window")
        for label in LABELS:
            self.score_vars[label].set(0)
            self.score_labels[label].set("—")

    def phase_changed(self):
        if self.locked:
            self.phase.set("test")
        self.finish_recording("Recording mode changed during key hold")

    def check_focus(self):
        if self.root.focus_get() is None:
            self.finish_recording("Window lost focus during key hold")

    def key_down(self, event):
        key = event.keysym.lower()
        if key not in KEYS or isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)):
            return
        if self.release_job:
            self.root.after_cancel(self.release_job)
            self.release_job = None
        if self.recording:
            if self.recording["key"] != key:
                self.status.set("Release the current label key before pressing another.")
            return "break"
        if not self.reader or time.monotonic_ns()-self.last_sample > 500_000_000:
            self.status.set("No fresh sensor data. Connect and wait for waveforms first.")
            return "break"
        if self.busy:
            self.status.set("Wait for training/evaluation to finish before recording.")
            return "break"
        if self.phase.get() == "test" and not self.model:
            self.status.set("Train the model before collecting held-out test recordings.")
            return "break"
        if self.phase.get() == "train" and recordings(self.data, "test"):
            self.status.set("This campaign has test data. Use a new --data folder to train another model.")
            return "break"
        self.recording = dict(key=key, label=KEYS[key], phase=self.phase.get(),
                              start=time.monotonic_ns(), rows=[], session=self.session.get(),
                              notes=self.notes.get(), issue=None)
        self.record_status.set(f"RECORDING {KEYS[key].upper()} ({self.phase.get()}) — release {key.upper()} to save")
        return "break"

    def key_up(self, event):
        if self.recording and event.keysym.lower() == self.recording["key"]:
            # after_idle cancels artificial release/press pairs from key autorepeat.
            cutoff = time.monotonic_ns()
            self.release_job = self.root.after_idle(lambda: self.finish_recording(cutoff=cutoff))
            return "break"

    def finish_recording(self, issue=None, cutoff=None):
        self.release_job = None
        if not self.recording:
            return
        cutoff = cutoff or time.monotonic_ns()
        self.consume(cutoff)
        rec, self.recording = self.recording, None
        try:
            path, meta = save_recording(self.data, rec["rows"], rec["label"], rec["phase"],
                                        rec["session"], rec["notes"], issue or rec["issue"])
            state = "saved" if meta["usable"] else "EXCLUDED: " + meta["reason"]
            self.record_status.set(f"{rec['label']}: {len(rec['rows'])} samples — {state}")
            self.log(f"{path.name}: {state}")
            self.refresh_counts()
        except Exception as e:
            self.log(f"SAVE FAILED: {e}")
            messagebox.showerror("Recording could not be saved", str(e))

    def consume(self, cutoff=None):
        if not self.reader:
            return
        prediction_due = False
        for _ in range(6000):
            try:
                row = self.reader.queue.get_nowait()
            except queue.Empty:
                break
            host, seq, stamp, *values = row
            gap = False
            if self.previous:
                old_host, old_seq, old_stamp, *_ = self.previous
                gap = (host-old_host > 500_000_000 or
                       (seq is not None and old_seq is not None and (seq-old_seq) % 2**32 != 1) or
                       (stamp is not None and old_stamp is not None and (stamp-old_stamp) % 2**32 > 100000))
            if gap:
                self.clear_prediction("STREAM GAP — WAITING FOR FRESH DATA")
                if self.recording:
                    self.recording["issue"] = "Stream gap/reset during recording"
            self.previous = row
            self.last_sample = host
            self.total_samples += 1
            if self.total_samples == 1:
                self.status.set("Connected: receiving raw W1/W2/W3 readings.")
            self.samples.append(values)
            self.sample_times.append(host)
            self.window.append(values)
            rec = self.recording
            if rec and host >= rec["start"] and (cutoff is None or host <= cutoff):
                rec["rows"].append(row)
                if len(rec["rows"]) > 120000:
                    rec["issue"] = "Recording too long; use one short swipe per key hold"
                    self.root.after_idle(lambda: self.finish_recording("Recording length limit exceeded"))
                    break
            self.since_prediction += 1
            if len(self.window) == WINDOW and self.since_prediction >= STRIDE:
                self.since_prediction %= STRIDE
                prediction_due = True
        # Save every acquired sample, but classify the latest window once per UI
        # batch. Replaying stale queued windows can otherwise freeze the UI and
        # cause further queue losses while the sensor continues streaming.
        if prediction_due and len(self.window) == WINDOW:
            self.predict()

    def predict(self):
        if not self.model:
            self.class_text.set("COLLECT TRAINING DATA")
            return
        raw = np.asarray(self.window)
        if np.any((raw <= 2) | (raw >= 4093)):
            self.clear_prediction("INVALID: CLIPPING")
            return
        forest = self.model["model"]
        probabilities = forest.predict_proba([features(raw)])[0]
        label = self.decision.update(probabilities, forest.classes_)
        self.class_text.set(label.upper())
        self.class_label.configure(fg=COLORS.get(label, MUTED),font=("Segoe UI",22,"bold"),height=1)
        scores = class_scores(probabilities, forest.classes_)
        for label,value in scores.items():
            self.score_vars[label].set(value*100)
            self.score_labels[label].set(f"{value:.0%}")
        self.prob_text.set("    ".join(f"{label}: {p:.0%}" for label,p in scores.items()) +
                           "    | Idle >=35% / materials >=65%; 3-window switch; uncalibrated")

    def tick(self):
        if self.reader:
            if self.reader.dropped != self.dropped_seen or self.reader.bad != self.bad_seen:
                if self.recording:
                    self.recording["issue"] = "Malformed serial input or host queue overflow during recording"
                self.dropped_seen, self.bad_seen = self.reader.dropped, self.reader.bad
                self.clear_prediction("INVALID SERIAL INPUT — WAITING FOR FRESH DATA")
            self.consume()
            age = (time.monotonic_ns()-self.last_sample)/1e9
            if age > .5:
                self.clear_prediction("SENSOR DATA STALE")
                if self.recording:
                    self.finish_recording("Sensor data stopped during recording")
            if self.reader.error:
                error = self.reader.error
                self.connect()
                self.status.set("Serial error: " + error)
        try:
            kind, result = self.results.get_nowait()
            self.busy = False
            self.train_button.configure(state="disabled" if self.locked else "normal")
            self.test_button.configure(state="normal")
            if kind == "error":
                self.status.set("Operation failed; see details below.")
                self.log(str(result))
                messagebox.showerror("Could not complete operation", str(result))
            elif kind == "train":
                self.status.set("Model trained and saved. Collect new held-out test swipes next.")
                self.model = result
                if self.guided:
                    self.phase.set("test")
                self.decision = Decision()
                self.log(self.report_text(result["validation"], "Validation") + f"\nFrozen model: {result['model_id'][:10]}. Select held-out test data and collect new swipes.")
            else:
                self.status.set("Held-out test evaluation saved.")
                report, path = result
                self.log(self.report_text(report, "HELD-OUT TEST") + f"\nFull report: {path}")
        except queue.Empty:
            pass
        if time.monotonic()-self.last_checkpoint >= 1:
            self.last_checkpoint = time.monotonic()
            self.checkpoint()
        self.root.after(20, self.tick)

    def checkpoint(self):
        train_counts, test_counts = counts(self.data, "train"), counts(self.data, "test")
        snapshot = dict(updated_local=datetime.now().isoformat(), connected=bool(self.reader),
                        total_samples=self.total_samples, last_sample_age_s=(time.monotonic_ns()-self.last_sample)/1e9,
                        unparsed=self.bad_seen, queue_losses=self.dropped_seen,
                        phase=self.phase.get(), recording=self.recording["label"] if self.recording else None,
                        train_counts=train_counts, test_counts=test_counts, busy=self.busy,
                        training_target=self.training_target,
                        permanent_model=self.locked,
                        model_id=self.model["model_id"] if self.model else None,
                        displayed=self.class_text.get(), status=self.status.get(),
                        recording_status=self.record_status.get())
        try:
            temp = self.data/"dashboard_status.tmp"
            temp.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            temp.replace(self.data/"dashboard_status.json")
        except OSError:
            pass
        if self.guided and not self.busy and not self.recording:
            if not self.model and min(train_counts.values()) >= self.training_target:
                self.start_train()
            elif self.model and not self.guided_test_done and min(test_counts.values()) >= 30:
                self.guided_test_done = True
                self.start_test()

    def draw(self):
        self.waveform_view.draw(self.samples,self.sample_times)
        timing="Host arrival timing" if not self.previous or self.previous[2] is None else "Device timestamps available"
        self.health.set(f"{self.total_samples:,} readings · {timing} · Unparsed {self.bad_seen} · Queue losses {self.dropped_seen} · Display pause does not pause acquisition")
        self.root.after(67,self.draw)

    def refresh_counts(self):
        texts = []
        for phase in ("train", "test"):
            current = counts(self.data, phase)
            texts.append(phase.upper()+": "+" / ".join(f"{label} {current[label]}" for label in LABELS))
        self.count_text.set("     |     ".join(texts))

    def run_background(self, kind, operation):
        if self.busy:
            return
        self.finish_recording("Operation started during key hold")
        self.busy = True
        self.train_button.configure(state="disabled")
        self.test_button.configure(state="disabled")
        self.status.set("Training…" if kind == "train" else "Evaluating held-out test recordings…")
        def work():
            try:
                self.results.put((kind, operation()))
            except Exception as e:
                self.results.put(("error", e))
        threading.Thread(target=work, daemon=True).start()

    def start_train(self):
        if self.locked:
            self.status.set("Permanent model active. Training cannot replace this version.")
            return
        if recordings(self.data, "test"):
            messagebox.showinfo("Model frozen", "This campaign already has test data. Start a new --data folder for another model, preserving these results.")
            return
        self.run_background("train", lambda: train(self.data))

    def start_test(self):
        if not self.model:
            messagebox.showinfo("Train first", "Collect training data and train the forest first.")
            return
        bundle = self.model
        self.run_background("test", lambda: test_model(self.data, bundle))

    @staticmethod
    def report_text(report, name):
        low, high = report["accuracy_95pct_wilson"]
        text = (f"{name}: {report['recordings']} recordings | Accuracy {report['accuracy']:.1%} "
                f"(95% interval {low:.1%}–{high:.1%}) | Macro F1 {report['macro_f1']:.3f}\n"
                f"Confusion matrix: actual rows / predicted columns: {', '.join(LABELS)}\n")
        text += "\n".join(f"{label:10s} {row}" for label, row in zip(LABELS, report["confusion_matrix"]))
        return text + f"\nStable display coverage: {report['display_coverage']:.1%}. Full metrics saved as JSON."

    def close(self):
        self.finish_recording("Application closed during key hold")
        if self.reader:
            self.reader.stop.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent/"data_sandpaper_training", help="Separate folder per frozen-model campaign")
    parser.add_argument("--port", help="Connect to this port automatically")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--guided", action="store_true", help="Automatically train at 30 holds/class, then evaluate at 30 new test holds/class")
    parser.add_argument("--training-target", type=int, default=30, help="Guided-mode training recording target per class")
    args = parser.parse_args()
    root = tk.Tk()
    if args.training_target < 5:
        parser.error("--training-target must be at least 5")
    app = Dashboard(root, args.data, guided=args.guided, training_target=args.training_target)
    if args.port:
        app.port.set(args.port)
        app.baud.set(str(args.baud))
        root.after(200, app.connect)
    root.mainloop()


if __name__ == "__main__":
    main()
