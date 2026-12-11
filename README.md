# E-Whisker

**Proof-of-concept project demonstrating biomimetic whisker sensing and
material classification.** This is an experimental engineering project, not a
polished or production-ready application.

## Demo

[Open the muted project demo](media/e-whisker-demo-muted.mp4). Its audio track
has been removed.

## Run it on Windows

### You need

- Windows 10 or 11
- 64-bit Python 3.11 with the `py` launcher
- Git for Windows
- The ESP32/e-whisker assembly connected over USB
- Firmware streaming at **921600 baud** with lines such as
  `W1:1770 W2:1775 W3:1770` (or comma-separated rows with 3-5 integer fields)

Close Arduino Serial Monitor/Plotter and other serial-terminal programs first.
The firmware and sensor assembly are not included in this repository.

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

## Components and connections

### Components confirmed by this project

- ESP32 development board, connected to the computer by USB
- Three e-whisker sensing channels, named **W1**, **W2**, and **W3**
- A Windows computer running this dashboard
- USB serial at 921600 baud between the ESP32 and computer

The project handoff identifies the three ADC inputs as GPIO35, GPIO33, and
GPIO34, in W1/W2/W3 order. Confirm that mapping against the exact ESP32 board
and firmware before rewiring. The original sensor element part numbers,
mechanical dimensions, analog front-end, supply rails, resistor values, and
complete grounding diagram were not preserved in this software repository.
They are deliberately not guessed here; use the original hardware notes or
inspect the existing assembly before changing its wiring.

### Signal-flow diagram

```mermaid
flowchart LR
    W1["Whisker channel W1"] -->|"analog signal"| P35["ESP32 GPIO35 / ADC"]
    W2["Whisker channel W2"] -->|"analog signal"| P33["ESP32 GPIO33 / ADC"]
    W3["Whisker channel W3"] -->|"analog signal"| P34["ESP32 GPIO34 / ADC"]
    P35 --> MCU["ESP32"]
    P33 --> MCU
    P34 --> MCU
    MCU <-->|"USB serial · 921600 baud"| PC["Windows PC · COM port"]
    PC --> APP["E-Whisker dashboard"]
```

This is the confirmed signal path, not a full electrical schematic: sensor
power, common ground, biasing, protection, and analog conditioning are not
specified in the available project files. Do not use the diagram alone to
build or power an unknown circuit.

## Science and biological inspiration

Rodents actively move their facial vibrissae to explore nearby space. Contact
deflects a whisker and stimulates receptors around its follicle; the resulting
signals help the animal infer contact, texture, and object location. Longer
whiskers can reach farther from the face, while shorter whiskers sample closer
surfaces. Their roles overlap and vary by species and behavior. Whiskers
complement vision rather than making rodents blind; touch is particularly
useful in darkness, tunnels, and close-range exploration.

Moles are **not rodents**. Many live underground and have limited vision, but
their tactile exploration also involves specialized snout organs (including
Eimer's organs) as well as other sensory systems. They are a useful analogy for
touch-guided exploration, not the animal model implemented by this project.

The e-whisker prototype applies the general idea of turning whisker motion and
surface contact into sensor signals. The ESP32 streams three ADC channels; the
software groups 256 samples at a time, extracts 42 time-domain and spectral
features, and applies a random forest to distinguish **idle**, **sandpaper**,
and **cardboard**. The channels are treated as W1/W2/W3 by the code; the model
does not simulate a rodent nervous system or separately infer biological
long-versus-short whisker roles. The hardware's exact transduction mechanism
is not documented here.

Background reading:

- Petersen, C. C. H. (2019), [Sensorimotor processing in the rodent barrel
  cortex](https://doi.org/10.1038/s41583-019-0200-y), *Nature Reviews
  Neuroscience* 20, 533–546.
- Catania, K. C. (2011), [The sense of touch in the star-nosed mole: from
  mechanoreceptors to the brain](https://doi.org/10.1098/rstb.2011.0128),
  *Philosophical Transactions of the Royal Society B* 366, 3016–3025.

There are no device timestamps in the legacy `W1:... W2:... W3:...` stream, so
spectral features are expressed in cycles per sample, not verified hertz. The
classifier scores are uncalibrated. The display starts in idle and uses a 35%
idle threshold plus three consecutive 65%-confidence material windows to
switch its displayed state. This stabilizes the display; it is not proof of
biological fidelity or general classification accuracy.

## Prototype results and limitations

The bundled model's grouped development validation classified 30/30 idle,
26/27 sandpaper, and 20/20 cardboard recordings correctly. The idle set came
from one continuous acquisition block. A separate untouched-idle block from
the same setup produced idle as the top raw class in 96.4% of correlated
windows. These results do not establish performance across different rooms,
devices, operators, or materials; treat them as prototype evidence, not a
general accuracy claim.

Original sensor recordings and their per-recording metadata are not published.
Keep any recordings or training campaigns outside the cloned repository. The
bundled model is a non-executable NumPy archive; legacy pickle-based `.joblib`
models are intentionally not loaded.

## Verify the download

```powershell
.\.venv\Scripts\python.exe .\launch.py --check
.\.venv\Scripts\python.exe -m unittest -v test_workflow
```

## Credits and project notes

- **Author:** [@tejaswibteggihalli](https://github.com/tejaswibteggihalli)
- **Python dependencies:** NumPy, scikit-learn, and pyserial; see
  [`requirements.txt`](requirements.txt) for pinned versions. Tkinter is part
  of the standard Windows Python installation.
- **Hardware and firmware:** required for live sensing, but maintained outside
  this repository.
- **License:** no open-source license is currently included. Do not assume
  permission to redistribute or reuse the code; contact the author for
  permission.
