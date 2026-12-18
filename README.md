# Data-Mining-Project
# Multi-Agent System for EEG-Based Dementia Detection

**Course:** CSC 84040 Data Mining (Fall 2026), CUNY Graduate Center
**Author:** Sumayia Rashid
**Assignment:** Code, Data and Artifacts for Final Class Research Project

## Overview

This project builds a multi-agent system (MAS) that detects dementia from resting-state EEG. It classifies three groups: Alzheimer's disease (A), frontotemporal dementia (F), and healthy controls (C). It also includes a lifestyle/health-factor variant of the MAS and follow-up analyses such as brain-age estimation and MMSE regression.

## Dataset

- **OpenNeuro ds004504**: resting-state EEG, 19 channels
- The raw data is **not included** in this submission because of its size. Download it from https://openneuro.org/datasets/ds004504 and set the data path at the top of the scripts: **[CHECK: variable name/path in your scripts]**
- `features.npz` contains the features extracted from the EEG, so the models can be run without reprocessing the raw data. **[CHECK: confirm this is true for your scripts]**

## Contents

### Code

| File | Description |
|---|---|
| `mas.py` | Main multi-agent system for EEG-based dementia detection |
| `mas_lifestyle.py` | Lifestyle/health-factor variant of the MAS |
| `eeg_dementia_final.py` | Final analysis pipeline **[CHECK: one-line description]** |
| `eeg_prevention_figures.py` | Generates the figures used in the write-up and presentation |

### Figures

| File | Description |
|---|---|
| `MAS_architecture.png` | Architecture diagram of the multi-agent system |
| `figure1_mas.png` | Figure 1: MAS overview |
| `fig_band_power.png` | EEG band power by group |
| `fig_brain_age_gap.png` | Brain-age gap by group |
| `fig_confusion_3class.png` | 3-class (A/F/C) confusion matrix |

### Results (CSV)

| File | Description |
|---|---|
| `cv_results.csv` | Cross-validation results |
| `confusion_3-class_AFC.csv` | 3-class confusion matrix |
| `confusion_A_vs_C.csv`, `confusion_A_vs_F.csv`, `confusion_F_vs_C.csv` | Pairwise confusion matrices |
| `band_importance.csv` | Feature importance by frequency band |
| `channel_importance.csv` | Feature importance by EEG channel |
| `band_power_by_group.csv` | Band power summary by diagnostic group |
| `brain_age.csv` | Per-subject brain-age predictions |
| `brain_age_gap_by_group.csv` | Brain-age gap summary by group |
| `mmse_regression.csv` | MMSE regression results |
| `table1_demographics.csv` | Participant demographics (Table 1) |
| `features.npz` | Extracted feature matrix and labels |

## How to Run

1. Install dependencies **[CHECK: edit to match your imports]**:
   ```bash
   pip install numpy pandas scipy scikit-learn matplotlib mne
   ```
2. Download ds004504 from OpenNeuro and update the data path in the scripts.
3. Run the main EEG MAS:
   ```bash
   python mas.py
   ```
4. Run the lifestyle variant:
   ```bash
   python mas_lifestyle.py
   ```
5. Run the final analysis and generate the figures:
   ```bash
   python eeg_dementia_final.py
   python eeg_prevention_figures.py
   ```

Outputs (CSVs, `features.npz`, and figures) are written to `results_final/`. **[CHECK: confirm output folder and run order]**

## Environment

- Python **[CHECK: version]**
- Tested on macOS

## Notes

- Results are from cross-validation on the ds004504 cohort. See `cv_results.csv` for per-fold and summary metrics.
- Random seeds are set in the scripts for reproducibility. **[CHECK: confirm]**
