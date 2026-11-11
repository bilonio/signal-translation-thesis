# Forearm-to-shank IMU signal translation for gait analysis

Code for the diploma thesis *Μετάφραση αδρανειακών σημάτων από τον πήχη στη γάμπα με βαθιά μάθηση για την ανάλυση βαδίσματος σε ελεύθερες συνθήκες* (Translating inertial signals from the forearm to the shank with deep learning for free-living gait analysis), Vasileios Aitsidis, School of Electrical and Computer Engineering, Aristotle University of Thessaloniki, 2026. Supervisor: Prof. Anastasios Delopoulos.

A 1D U-Net translates tri-axial forearm acceleration into shank acceleration. The translated signal is evaluated directly and through a downstream gait event detector (initial contact and toe off). Everything runs at 12.5 Hz.

## Data

- **NEWBEE** (Losing & Hasenjäger, *A Multi Modal Gait Database of Natural Everyday Walk in an Urban Environment*, Scientific Data, 2022, <https://www.nature.com/articles/s41597-022-01580-3>). It is not included here; download it from the source given in the paper.
- **SENS Motion** recordings made for the thesis are not public. The scripts under `sens-motion/` show how they were processed.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run every script from the repository root with:

```bash
export PROJECT_ROOT=$PWD PYTHONPATH=$PWD
```

## Pipeline

### 1. NEWBEE preprocessing

| Step | Command | Output |
|---|---|---|
| Inverse calibration (world-frame free acceleration back to the sensor frame, gravity restored) | edit `source_dir` in `save_data.py`, then `python save_data.py` | `data/<id>/<course>/calibrated_xsens.csv`, `raw_xsens.csv` |
| Resampling to 12.5 Hz, filtering, event labels on the new grid | `python src/preprocessing.py` | `data/<id>/<course>/preprocessed_xsens.csv` |

Settings (participants, sampling rate, window size, features) are in `src/config.yaml`.

### 2. Translation U-Net (leave-one-subject-out)

```bash
python src/u_net.py --fixed-epochs --seed 0        # one run, all 20 folds
zsh src/run_final_and_grid.sh                       # 3 final seeds + kernel x learning-rate grid
python src/summarize_final_runs.py                  # tables and grid heatmap
```

The architecture is `build_unet` in `src/core.py`. Each run is saved in `experiments/<date>_unet*/`.

### 3. Gait event detection

Set `SEGMENT` at the top of `src/event_detector.py` and run it once per sensor:

```bash
python src/event_detector.py      # SEGMENT = "RightLowerLeg"
python src/event_detector.py      # SEGMENT = "RightForeArm"
python src/compare_event_routes.py --unet-run experiments/<u_net run folder>
```

`compare_event_routes.py` compares the three routes (real shank, translated shank, forearm) per participant with Wilcoxon signed-rank tests and Bonferroni correction. Without `--unet-run` it uses the most recent folder whose name ends in `_unet`.

### 4. SENS Motion (free-living)

| Step | Script |
|---|---|
| Convert device exports (`.bin`) to CSV | `sens-motion/create_data.py` |
| Clock alignment, low-pass filter, resampling to the common 80 ms grid | `sens-motion/src/preprocess.py` |
| NEWBEE model applied directly (zero-shot) | `sens-motion/src/test_unet.py` |
| Fine-tuning vs training from scratch (leave-one-session-out) | `sens-motion/src/finetune_unet.py` |
| SENS-only training, per-half analysis and time-shift diagnostic | `sens-motion/src/train_unet.py` |
| Event detection routes on SENS | `sens-motion/src/sens_event_routes.py` |

## Other folders

`archive/` holds the BiLSTM structured-prediction approach (Robberechts et al.) that the thesis tried before the per-sample event detector. It is kept for reference, is not part of the final pipeline and imports paths from its original place under `src/`, so it does not run as-is.
