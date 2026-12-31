# Concrete Compressive Strength Prediction with Multilayer Perceptron (PyTorch & R)

A rigorous non-linear regression and factorial statistical evaluation of High-Performance Concrete (HPC) compressive strength using **Multilayer Perceptron (MLP)** neural networks, implemented in **Python (PyTorch)** and benchmarked in **R (`neuralnet`)** and **OLS Linear Regression**.

## Problem & Objective
Standard 28-day concrete compressive strength testing is destructive and time-consuming, while classical linear regression (`OLS`) fails to capture complex non-linear interactions among concrete ingredients (`cement`, `slag`, `fly ash`, `water`, `superplasticizer`, `coarse/fine aggregates`, and `age`). This project evaluates how activation functions and loss functions impact regression accuracy and training efficiency under a controlled **3 × 3 factorial experimental design** across **10 random seeds**.

## Methodology & Pipeline
1. **Leakage-Free Preprocessing (`n = 1,030` → `1,005` clean records):**
   - Removed `25` exact duplicates (`0` missing values); verified multicollinearity (`all VIF < 7.50`).
   - Partitioned data via an `80:20` outer split (`804` train/val, `201` held-out test) and `90:10` inner split (`724` train, `80` validation), fitting `MinMaxScaler` strictly on training folds.
2. **3 × 3 Factorial Experiment (10 Random Seeds):**
   - **Activations:** `Sigmoid` (Xavier init), `Tanh` (Xavier init), `ReLU` (He/Kaiming init).
   - **Loss Functions:** `MSE`, `MAE`, `Huber (δ = 0.1)`.
   - **Training:** `Adam` (`lr = 0.01`, `batch_size = 32`, `early stopping patience = 25`).
3. **Statistical Evaluation & Diagnostics:**
   - **Two-Way ANOVA** & **Kruskal-Wallis** tests on test `RMSE` and `R²`.
   - **Depth Variations** (`[64]`, `[64, 32]`, `[128, 64]`, `[128, 64, 32]`) with paired t-tests, Wilcoxon signed-rank tests, and **5-Fold Cross-Validation**.
   - Formal residual diagnostics: **Shapiro-Wilk**, **Breusch-Pagan**, and **Durbin-Watson**.

## Key Results

| Model Configuration | Test RMSE (MPa) | Test MAE (MPa) | Test MAPE (%) | Test R² | Avg. Epochs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline OLS (Linear)** | 11.1922 | 8.8960 | 34.69% | 0.5801 | — |
| **MLP-Sigmoid-MSE** `[64]` | 7.3148 ± 0.4605 | 5.4514 ± 0.3471 | 18.20% | 0.8199 ± 0.0233 | 183.6 |
| **MLP-Tanh-Huber** `[64]` | 7.3621 ± 0.7227 | 5.4606 ± 0.5618 | 18.13% | 0.8166 ± 0.0378 | 155.8 |
| **MLP-ReLU-MSE** `[64]` | 6.0211 ± 0.1838 | 4.2470 ± 0.1299 | 14.71% | 0.8784 ± 0.0074 | 96.9 |
| **MLP-ReLU-Huber** `[64]` | 5.9781 ± 0.3067 | 4.1623 ± 0.2164 | 14.07% | 0.8799 ± 0.0125 | **92.3** |
| **Optimal MLP-ReLU-Huber** `[64, 32]` | **5.6529 ± 0.3017** | **3.8005 ± 0.2758** | **12.84%** | **0.8926 ± 0.0114** | — |

- **~49.5% Error Reduction:** The optimal 2-layer `[64, 32]` ReLU + Huber model (`2,689` parameters) reduced test `RMSE` from `11.1922 MPa` (`OLS`) to `5.6529 MPa` (`5-Fold CV R² = 0.8777 ± 0.0094`).
- **Statistical Significance (Two-Way ANOVA):** Activation function choice had a highly significant effect on `RMSE` (`F = 72.98`, `p = 7.53e-19`; Kruskal-Wallis `p = 2.20e-13`), whereas loss function (`p = 0.6414`) and interaction (`p = 0.6183`) were not statistically significant at `α = 0.05`.

## Visualizations

### Model Comparison vs. OLS Baseline (`R²` & `RMSE`, Mean ± SD)
![Model Comparison](figures/Gambar_5_Komparasi_Model.png)

### Actual vs. Predicted & Training Convergence
| Actual vs. Predicted (`Test Set, n = 201`) | Training & Validation Loss Curve |
| :---: | :---: |
| ![Actual vs Predicted](figures/Gambar_8_Aktual_vs_Prediksi.png) | ![Loss Curve](figures/Gambar_6_Loss_Curve.png) |

### Residual Diagnostics & Activation Derivative Curves
| Residual Plot (Homoscedasticity Check) | Activation Derivatives (`Sigmoid`, `Tanh`, `ReLU`) |
| :---: | :---: |
| ![Residual Plot](figures/Gambar_9_Residual_Plot.png) | ![Activation Derivatives](figures/Gambar_7_Kurva_Turunan_Aktivasi.png) |

## Repository Structure
- `run_experiments_rigorous.py` — Full PyTorch factorial experiment, ANOVA, depth comparison, 5-fold CV, diagnostics, and 300 DPI plotting.
- `pipeline_komparasi_r.R` — Comparative R implementation using `neuralnet` with custom `ReLU` activation.
- `Concrete_Data.xls` & `concrete_cleaned.csv` — Raw and deduplicated UCI Concrete Compressive Strength datasets.
- `hasil_evaluasi_model.csv` — Summary evaluation table.
- `Makalah_Final_Revisi_MLP_Concrete.pdf` — Full technical report (Indonesian).
- `figures/` — 9 publication-grade 300 DPI figures (`Gambar_1` to `Gambar_9`).

## Tools Used
`Python` (`PyTorch`, `Scikit-Learn`, `Statsmodels`, `SciPy`, `Pandas`, `Seaborn`) · `R` (`neuralnet`, `readxl`)
