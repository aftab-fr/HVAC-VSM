# Coverage-planned few-shot virtual sub-metering of HVAC loads

Code for the paper "Coverage-Planned Few-Shot Virtual Sub-Metering of HVAC Loads with Time-Series Foundation Models"
(M.A. Uddin, R. Hasan, R.J. Lia, J. Gaber, M. Abdou Tankari, J. Arkhangelski; submitted to *Energy and AI*).

A portable sub-meter records the HVAC load for a few weeks; a model calibrated on those weeks then estimates the
HVAC load for a year from the main meter, outdoor temperature and calendar. The code compares label-free
disaggregation, few-shot regression, cross-building transfer and time-series foundation models (TimesFM 3.0,
Chronos-2, Moirai, Chronos-2 with LoRA) under different campaign designs, on 40 buildings from four open datasets.

## Install

Python 3.11. Two environments, because Moirai (uni2ts) pins older packages:

    python -m venv .venv
    .venv/Scripts/python -m pip install -r requirements_main.txt
    python -m venv .venv_moirai
    .venv_moirai/Scripts/python -m pip install -r requirements_moirai.txt

Model weights download from Hugging Face on first use. All runs in the paper used a CPU only.

## Data

All datasets are public and are not redistributed here. Put them under `data/`:

| Dataset | Source | Folder |
| --- | --- | --- |
| ADRENALIN | Zenodo, DOI 10.5281/zenodo.19553414 | `data/adrenalin` |
| LBNL Building 59 | Dryad, DOI 10.7941/D1N33Q | `data/lbnl59` |
| GreEn-ER | Mendeley Data, DOI 10.17632/h8mmnthn5w.1 | `data/greener` |
| BDG2 (Building Data Genome Project 2) | github.com/buds-lab/building-data-genome-project-2 (cleaned meter files, metadata, weather) | `data/bdg2` |

`buildings.csv` lists the buildings used (Cohort A: ADRENALIN, GreEn-ER, LBNL 59; Cohort B: 31 BDG2 buildings).

## Run

    # 1. Data preparation: hourly building frames
    python step6.py                                  # download ADRENALIN and LBNL 59 into data/
    python step7.py                                  # reduce them to hourly tables in data/hourly
    python build_frames.py data frames               # Cohort A
    python bdg2.py data/bdg2 frames_b --per-site 5 --seed 0   # Cohort B

    # 2. Experiments (results in results_cov/<model>/<building>.csv; finished buildings are skipped)
    python run_cov.py --model fast                   # label-free, regression, transfer, conformal intervals
    python run_cov.py --model tfm3                   # TimesFM 3.0
    python run_cov.py --model chronos2               # Chronos-2
    python run_cov.py --model lora                   # Chronos-2 with LoRA
    python run_cov.py --model ablation               # ablation, Cohort A
    .venv_moirai/Scripts/python run_moirai.py        # Moirai 1.1

## Files

| File | Content |
| --- | --- |
| `covlib.py` | Campaign designs, coverage and novelty, conformal and coverage-adaptive intervals, metrics |
| `vsm.py` | Energy signature, baselines, physics features, guard |
| `tsfm.py` | Adapters for TimesFM 3.0, Chronos-2 and LoRA fine-tuning |
| `run_cov.py`, `run_moirai.py` | Experiment runners |
| `step6.py`, `step7.py`, `greener.py`, `build_frames.py`, `bdg2.py` | Data download and preparation |

## Model licences

TimesFM 3.0 weights: Google's model licence (non-commercial). TimesFM 2.5 and Chronos-2: Apache-2.0.
Moirai 1.1: CC BY-NC 4.0.
