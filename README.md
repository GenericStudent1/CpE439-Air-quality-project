# Predicting CO from Low-Cost Gas Sensors: MLP versus Linear Regression

CpE-439 Deep Learning course project, Kuwait University, Fall 2026–2027
Team: Bashayer Ali (2211122109) and Dana Hani Saleh (2221127070). Supervised by Dr. Mohammad A. Jeragh.

**Question.** Does a small multilayer perceptron (MLP) trained from scratch predict hourly CO concentration
(`CO(GT)`, mg/m³) better than Linear Regression on the UCI Air Quality dataset, and under what condition does that change?

**Success criterion.** Lower RMSE than Linear Regression on the held-out test set (MLP: mean ± SD over seeds 0, 1, 2).

## Main results

With the settings from our proposal, **the baseline wins**: on validation every MLP run is worse than Linear Regression
(RMSE 0.980–1.008 vs 0.936 mg/m³), and changing the width (16 vs 32 neurons) or depth (1 vs 2 hidden layers) makes no
detectable difference. The reasons are over-fitting under a distribution shift (validation is winter, training is mostly
warm months) and the hours where all sensor inputs are missing, which cause 38–52% of each model's squared error.
Strong weight decay (α = 3) and time-of-day inputs make the MLP tie with the baseline on validation (0.921 vs 0.924).

Final test evaluation (test set used once, settings fixed on validation; sensor + time inputs):

| Test set (1,259 hours, 54 days) | RMSE, all hours | RMSE, hours with sensor data | MAE |
|---|---|---|---|
| Linear Regression | 0.676 | 0.501 | 0.413 |
| **MLP (1 hidden layer, 32 neurons, α = 3), seeds 0–2** | **0.648 ± 0.001** | **0.460 ± 0.001** | **0.367 ± 0.001** |

The MLP is better on every seed, about 4% lower RMSE. Both models still under-predict CO above 5 mg/m³.
Full details are in `report/CpE439_AirQuality_Final_Report.docx`.

## Repository contents

```
notebooks/
  CpE439_AirQuality_Project.ipynb            baseline checkpoint: data pipeline, baseline, first MLP, early error analysis
  CpE439_AirQuality_Experiments_final.ipynb  all results in the report: controlled comparisons, early error analysis,
                                             follow-up experiments, final test evaluation, error analysis by CO level, cost
report/      final report (Word)
figures/     figures used in the report (nb_* are plots from the final notebook)
data/        put AirQualityUCI.csv here (see data/README.md)
requirements.txt, environment.yml
```

## How to reproduce

1. Install Python 3.11 or newer and the packages:
   ```
   pip install -r requirements.txt
   ```
   (or `conda env create -f environment.yml` then `conda activate airquality-co`)
2. Download `AirQualityUCI.csv` (see `data/README.md`) and put it in `data/`.
   The final notebook also finds it in its own folder; the baseline checkpoint notebook needs it in `notebooks/`.
3. Open `notebooks/CpE439_AirQuality_Experiments_final.ipynb` and choose *Run All*.
   It prints every table in the report, in order.

Seeds are fixed (0, 1, 2) and the split has no randomness, so the numbers are the same on every run with the same
library versions. The whole notebook needs only a few minutes on a laptop CPU; no GPU is required.

## Settings

| Setting | Value |
|---|---|
| Target | `CO(GT)`, mg/m³ (rows without a CO value removed; 7,674 rows remain) |
| Inputs | 5 metal-oxide sensors (PT08.S1–S5), T, RH, AH; final models also use hour of day (sine, cosine) and a weekend flag |
| Split | whole days in time order: 70% train (10 Mar–15 Dec 2004), 15% validation (16 Dec 2004–9 Feb 2005), 15% test (10 Feb–4 Apr 2005) |
| Preprocessing | `-200` → missing; median imputation and standard scaling fitted on the training split only |
| Baseline | ordinary least-squares Linear Regression |
| Final MLP | 1 hidden layer, 32 ReLU neurons, Adam, learning rate 0.001, max 450 epochs, L2 α = 3 |
| Seeds | 0, 1, 2 |

## Cost

Measured on our laptop (Intel Core i7-1255U, Windows 11, Python 3.11.4, scikit-learn 1.9.1) with the cost cell of the
final notebook: Linear Regression trains in 0.021 s and the final MLP in 1.34 s per seed; prediction takes 0.0024 ms
(Linear Regression) and 0.0045 ms (MLP) per hour of data.

## Attribution

- Data: Vito, S. (2008). *Air Quality* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59K5F (CC BY 4.0).
  De Vito, S., et al. (2008). On field calibration of an electronic nose for benzene estimation in an urban pollution
  monitoring scenario. *Sensors and Actuators B: Chemical, 129*(2), 750–757.
- Libraries: scikit-learn, pandas, NumPy, Matplotlib, Jupyter.
- AI use: see Appendix F (AI-Use Note) of the report.
