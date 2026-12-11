# E-Whisker Live Signal Lab

A Windows desktop dashboard for reading three e-whisker sensor channels over
USB serial, viewing live waveforms, recording labeled swipes, and training or
evaluating a random-forest classifier.

The repository includes a frozen example model for **idle**, **sandpaper**, and
**cardboard**. It does not include the original sensor recordings. Bring an
ESP32/e-whisker device to use the live dashboard.

## Requirements

- Windows 10 or 11
- Python 3.11 (64-bit) and the Python Launcher (`py`)
- An ESP32/e-whisker device connected over USB serial
- The device must stream three integer ADC readings, e.g.
  `W1:1770 W2:1775 W3:1770`, at 921600 baud. CSV rows with three, four, or five
  integer fields are also accepted.
- Close Arduino Serial Monitor/Plotter or other programs using the serial port.

Dependencies are pinned in `requirements.txt`: NumPy, scikit-learn, pyserial,
and joblib. Tkinter is included with the standard Windows Python installer.

## Download and setup

Open PowerShell:

```powershell
git clone https://github.com/tejaswibteggihalli/E-Whisker.git
cd E-Whisker
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If PowerShell says `git` is not recognized, install Git for Windows and open a
new PowerShell window. If `py -3.11` is unavailable, install 64-bit Python 3.11
and enable the Python Launcher.

## Run the pretrained model

Close Arduino Serial Monitor/Plotter, connect the ESP32, then run:

```powershell
.\start_dashboard.bat
```

The launcher uses the local `.venv` when present, otherwise `py -3.11`. It opens
COM3 at 921600 baud and restores an already-open dashboard instead of opening a
second connection.

To use a different serial port, run:

```powershell
.\.venv\Scripts\python.exe .\dashboard.py --data .\data_idle_candidate_02 --port COM5
```

Replace `COM5` with the port shown by Device Manager. The bundled pretrained
model is pinned and cannot be overwritten by the dashboard.

## Train your own model

Use a new data directory outside the cloned repository so sensor readings do
not end up in Git:

```powershell
.\.venv\Scripts\python.exe .\dashboard.py `
  --data "$env:LOCALAPPDATA\EWhisker\my_campaign" `
  --port COM3 `
  --guided `
  --training-target 30
```

In the dashboard, click the main panel to give it keyboard focus. For each
example, hold the key during one recording and release it afterward:

- **H** — idle; leave the whiskers untouched
- **J** — sandpaper; swipe sandpaper
- **K** — cardboard; swipe cardboard

Guided mode trains after 30 usable training recordings per class, then switches
to fresh test collection. Collect new examples for all three classes and keep
test swipes separate from training. The test target is also 30 per class.
Training uses equal class weights, grouped recording splits, and constrained
forest settings; these reduce overfitting risk but do not guarantee
generalization. Each campaign directory may contain raw sensor recordings and
should be treated as private.

## Verify the install

Check that dependencies and the bundled model load:

```powershell
.\.venv\Scripts\python.exe .\launch.py --check
```

Run the software tests:

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_workflow
```

After training a model in your own data directory, audit that local dataset:

```powershell
.\.venv\Scripts\python.exe .\audit.py `
  --data "$env:LOCALAPPDATA\EWhisker\my_campaign"
```

## Bundled model and limitations

The bundled model was trained without class or per-sample weights. Its grouped
development validation scored 30/30 idle clips, 26/27 sandpaper, and 20/20
cardboard. The idle clips in that validation came from one continuous
acquisition block and are not 30 independent environments.

On a separate two-minute untouched-idle block from the same setup, idle was the
raw top class in 1,804/1,871 windows (96.4%). These readings are correlated and
were collected in one environment; this does not establish accuracy in other
rooms, power conditions, sessions, or on new material swipes. The model scores
are uncalibrated.

The display starts in idle. It uses a 35% idle threshold and requires three
consecutive material windows at 65% to switch to sandpaper or cardboard. The
display policy stabilizes the UI; it does not change the raw sensor signal or
prove that every window is classified correctly.

The default model directory contains only the inference model and redacted,
aggregate validation data. Original CSV recordings, campaign metadata, local
logs, and previous model archives are intentionally not published.
