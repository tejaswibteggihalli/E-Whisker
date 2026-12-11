# E-Whisker

**Proof-of-concept project demonstrating live e-whisker sensing and material
classification.** This is an experimental engineering project, not a polished
or production-ready application.

## Demo

[Open the muted project demo](media/e-whisker-demo-muted.mp4). The audio track
has been removed; the original video is not included.

## Run it on Windows

### You need

- Windows 10 or 11
- 64-bit Python 3.11 with the `py` launcher
- Git for Windows
- The ESP32/e-whisker device connected over USB
- The device streaming at **921600 baud** using lines such as
  `W1:1770 W2:1775 W3:1770` (or comma-separated rows with 3-5 integer fields)

Close Arduino Serial Monitor/Plotter and other serial-terminal programs first.
The firmware and sensor hardware are not included in this repository.

### Copy, install, run

Open PowerShell and paste:

```powershell
git clone https://github.com/tejaswibteggihalli/E-Whisker.git
cd E-Whisker
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\start_dashboard.bat
```

The dashboard uses the bundled, pinned example model and tries **COM3** at
921600 baud. If your device is on another port, find it in Windows Device
Manager and run (replace `COM5`):

```powershell
.\.venv\Scripts\python.exe .\dashboard.py --data .\data_idle_candidate_02 --port COM5
```

If `py -3.11` is not recognized, install 64-bit Python 3.11 and its Python
Launcher, then repeat the commands above. If `git` is not recognized, install
Git for Windows and reopen PowerShell.

## What this demonstrates

- Three live sensor channels and their waveforms
- A frozen random-forest model with **idle**, **sandpaper**, and **cardboard**
  output classes
- Recording and grouped evaluation workflows for further experiments

The bundled model's grouped development validation classified 30/30 idle,
26/27 sandpaper, and 20/20 cardboard recordings correctly. The idle set came
from one continuous acquisition block; these results do not establish
performance across different rooms, devices, operators, or materials. A
separate untouched-idle block from the same setup produced idle as the top raw
class in 96.4% of correlated windows. Treat these numbers as prototype
evidence, not a general accuracy claim.

The original sensor recordings and their per-recording metadata are not
published. If you collect data or run training, keep your data outside the
cloned repository.

## Verify the download

```powershell
.\.venv\Scripts\python.exe .\launch.py --check
.\.venv\Scripts\python.exe -m unittest -v test_workflow
```

## Credits and project notes

- **Author:** [@tejaswibteggihalli](https://github.com/tejaswibteggihalli)
- **Python dependencies:** NumPy, scikit-learn, pyserial, and joblib; see
  [`requirements.txt`](requirements.txt) for pinned versions. Tkinter is part
  of the standard Windows Python installation.
- **Hardware and firmware:** required to use the live sensor dashboard, but
  maintained outside this repository.
- **License:** no open-source license is currently included. Do not assume
  permission to redistribute or reuse the code; contact the author for
  permission.
