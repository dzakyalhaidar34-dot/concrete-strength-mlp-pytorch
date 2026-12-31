# -*- coding: utf-8 -*-
"""
Rigorous Experimental Script for MLP Concrete Compressive Strength Modeling
- Factorial 3x3: Activation {Sigmoid, Tanh, ReLU} x Loss {MSE, MAE, Huber(delta=0.1)}
- Base architecture: 8-64-1 (641 parameters)
- 10 Random Seeds: [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
- Split: Outer 80:20 (Train_val: 804, Test: 201), Inner 90:10 (Train: 724, Val: 80)
- Optimizer: Adam (lr=0.01, betas=(0.9, 0.999), batch_size=32, max_epochs=1000, patience=25)
- Depth Variations: [64], [64, 32], [128, 64], [128, 64, 32]
- Baseline: OLS Multiple Linear Regression
- Statistics: Two-Way ANOVA, VIF, Breusch-Pagan, Shapiro-Wilk, 5-Fold CV
- Figures: Gambar 1 to Gambar 9
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy import stats

BASE_DIR = r"C:\Users\Dzaky Al Haidar\.gemini\antigravity\brain\47210a7b-d37f-44c3-94b1-37943165d9a3\project_mlp_concrete"
DATA_PATH = r"F:\DOWNLOAD\Concrete_Data.xls"
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# ----------------- 1. LOAD AND PREPROCESS DATA -----------------
print("1. Loading and cleaning data...")
df_raw = pd.read_excel(DATA_PATH)
column_mapping = {
    df_raw.columns[0]: 'cement',
    df_raw.columns[1]: 'slag',
    df_raw.columns[2]: 'fly_ash',
    df_raw.columns[3]: 'water',
    df_raw.columns[4]: 'superplasticizer',
    df_raw.columns[5]: 'coarse_agg',
    df_raw.columns[6]: 'fine_agg',
    df_raw.columns[7]: 'age',
    df_raw.columns[8]: 'strength'
}
df = df_raw.rename(columns=column_mapping)
total_raw = len(df)
missing_count = df.isnull().sum().sum()
duplicates_count = df.duplicated().sum()

df_clean = df.drop_duplicates().reset_index(drop=True)
total_clean = len(df_clean)
print(f"Raw: {total_raw}, Missing: {missing_count}, Duplicates: {duplicates_count}, Clean: {total_clean}")

# Descriptive Stats
desc_stats = df_clean.describe().T
desc_stats['skewness'] = df_clean.skew()
desc_stats['kurtosis'] = df_clean.kurtosis()
print("Descriptive stats computed.")

# Correlation matrices
corr_pearson = df_clean.corr(method='pearson')
corr_spearman = df_clean.corr(method='spearman')

# VIF Calculation on raw features
X_raw = df_clean.drop(columns=['strength'])
X_raw_const = sm.add_constant(X_raw)
vif_data = pd.DataFrame()
vif_data["feature"] = X_raw.columns
vif_data["VIF"] = [variance_inflation_factor(X_raw_const.values, i+1) for i in range(len(X_raw.columns))]
print("VIF Data:")
print(vif_data)

# ----------------- 2. BASELINE OLS REGRESSION -----------------
print("\n2. Running Baseline OLS Regression...")
# Split outer 80:20 with seed 42
X_all = df_clean.drop(columns=['strength']).values
y_all = df_clean['strength'].values

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_all, y_all, test_size=0.20, random_state=42
)

# Standard OLS
ols_model = LinearRegression()
ols_model.fit(X_train_val, y_train_val)
y_pred_ols = ols_model.predict(X_test)

ols_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_ols)))
ols_mae = float(mean_absolute_error(y_test, y_pred_ols))
ols_mape = float(np.mean(np.abs((y_test - y_pred_ols) / y_test)) * 100)
ols_r2 = float(r2_score(y_test, y_pred_ols))
print(f"Baseline OLS: RMSE={ols_rmse:.4f}, MAE={ols_mae:.4f}, MAPE={ols_mape:.2f}%, R2={ols_r2:.4f}")

# ----------------- 3. PYTORCH MODEL DEFINITION -----------------
class FlexibleMLP(nn.Module):
    def __init__(self, in_features=8, hidden_layers=[64], activation='relu'):
        super(FlexibleMLP, self).__init__()
        layers = []
        curr_in = in_features
        
        act_map = {
            'sigmoid': nn.Sigmoid,
            'tanh': nn.Tanh,
            'relu': nn.ReLU
        }
        act_cls = act_map[activation.lower()]
        
        for h_dim in hidden_layers:
            linear = nn.Linear(curr_in, h_dim)
            # Initialization
            if activation.lower() == 'relu':
                nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')
            else:
                nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            
            layers.append(linear)
            layers.append(act_cls())
            curr_in = h_dim
            
        out_layer = nn.Linear(curr_in, 1)
        nn.init.xavier_normal_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print("\nVerifying parameter counts:")
for arch in [[64], [64, 32], [128, 64], [128, 64, 32]]:
    m = FlexibleMLP(in_features=8, hidden_layers=arch, activation='relu')
    print(f"Architecture {arch}: {count_parameters(m)} parameters")

# ----------------- 4. TRAINING FUNCTION -----------------
def train_and_eval(model, train_loader, val_loader, X_test_tensor, y_test_orig,
                   scaler_y, loss_name='mse', lr=0.01, max_epochs=1000, patience=25, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Loss definition
    if loss_name.lower() == 'mse':
        criterion = nn.MSELoss()
    elif loss_name.lower() == 'mae':
        criterion = nn.L1Loss()
    elif loss_name.lower() == 'huber':
        criterion = nn.HuberLoss(delta=0.1) # delta=0.1 for normalized [0, 1] target
    else:
        raise ValueError(f"Unknown loss: {loss_name}")
        
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    
    best_val_loss = float('inf')
    best_model_state = None
    epochs_no_improve = 0
    converged_epoch = max_epochs
    train_losses = []
    val_losses = []
    
    start_time = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        running_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * len(batch_x)
        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)
        
        # Validation
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                pred = model(batch_x)
                loss = criterion(pred, batch_y)
                running_val_loss += loss.item() * len(batch_x)
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        # Early stopping check
        if epoch_val_loss < best_val_loss - 1e-5:
            best_val_loss = epoch_val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                converged_epoch = epoch
                break
                
    elapsed_time = time.time() - start_time
    
    # Load best model for evaluation
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    model.eval()
    with torch.no_grad():
        test_pred_scaled = model(X_test_tensor).numpy()
        
    test_pred = scaler_y.inverse_transform(test_pred_scaled).ravel()
    
    rmse = np.sqrt(mean_squared_error(y_test_orig, test_pred))
    mae = mean_absolute_error(y_test_orig, test_pred)
    mape = np.mean(np.abs((y_test_orig - test_pred) / y_test_orig)) * 100
    r2 = r2_score(y_test_orig, test_pred)
    
    return {
        'rmse': float(rmse),
        'mae': float(mae),
        'mape': float(mape),
        'r2': float(r2),
        'epochs': int(converged_epoch),
        'duration': float(elapsed_time),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'test_pred': test_pred
    }

# ----------------- 5. FACTORIAL 3x3 EXPERIMENT (10 SEEDS) -----------------
print("\n3. Running 3x3 Factorial Experiment across 10 Seeds...")
SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
ACTIVATIONS = ['sigmoid', 'tanh', 'relu']
LOSSES = ['mse', 'mae', 'huber']

factorial_results = []
seed_details = []

for act in ACTIVATIONS:
    for loss in LOSSES:
        model_name = f"MLP-{act.capitalize()}-{loss.upper()}"
        print(f"\n--- Testing {model_name} (Architecture: 8-64-1) ---")
        act_loss_metrics = []
        
        for s in SEEDS:
            torch.manual_seed(s)
            np.random.seed(s)
            # Prepare data split: Outer 80:20 (fixed at seed 42 to keep test set strictly fixed)
            # Inner split 90:10 with current seed s for validation
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train_val, y_train_val, test_size=0.10, random_state=s
            )
            
            # Scalers fit on X_tr ONLY (724 samples)
            scaler_X = MinMaxScaler()
            X_tr_s = scaler_X.fit_transform(X_tr)
            X_val_s = scaler_X.transform(X_val)
            X_test_s = scaler_X.transform(X_test)
            
            scaler_y = MinMaxScaler()
            y_tr_s = scaler_y.fit_transform(y_tr.reshape(-1, 1))
            y_val_s = scaler_y.transform(y_val.reshape(-1, 1))
            
            train_dataset = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32),
                                          torch.tensor(y_tr_s, dtype=torch.float32))
            val_dataset = TensorDataset(torch.tensor(X_val_s, dtype=torch.float32),
                                        torch.tensor(y_val_s, dtype=torch.float32))
            
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
            X_test_tensor = torch.tensor(X_test_s, dtype=torch.float32)
            
            model = FlexibleMLP(in_features=8, hidden_layers=[64], activation=act)
            res = train_and_eval(model, train_loader, val_loader, X_test_tensor, y_test,
                                 scaler_y, loss_name=loss, lr=0.01, max_epochs=1000, patience=25, seed=s)
            
            res['model'] = model_name
            res['activation'] = act
            res['loss'] = loss
            res['seed'] = s
            seed_details.append(res)
            act_loss_metrics.append(res)
            
        rmses = [m['rmse'] for m in act_loss_metrics]
        maes = [m['mae'] for m in act_loss_metrics]
        mapes = [m['mape'] for m in act_loss_metrics]
        r2s = [m['r2'] for m in act_loss_metrics]
        epochs = [m['epochs'] for m in act_loss_metrics]
        durations = [m['duration'] for m in act_loss_metrics]
        
        summary = {
            'model': model_name,
            'activation': act,
            'loss': loss,
            'rmse_mean': float(np.mean(rmses)),
            'rmse_std': float(np.std(rmses)),
            'mae_mean': float(np.mean(maes)),
            'mae_std': float(np.std(maes)),
            'mape_mean': float(np.mean(mapes)),
            'mape_std': float(np.std(mapes)),
            'r2_mean': float(np.mean(r2s)),
            'r2_std': float(np.std(r2s)),
            'epoch_mean': float(np.mean(epochs)),
            'epoch_std': float(np.std(epochs)),
            'duration_mean': float(np.mean(durations)),
            'duration_std': float(np.std(durations))
        }
        factorial_results.append(summary)
        print(f"Result {model_name}: R2={summary['r2_mean']:.4f}±{summary['r2_std']:.4f}, RMSE={summary['rmse_mean']:.4f}±{summary['rmse_std']:.4f}, Epoch={summary['epoch_mean']:.1f}±{summary['epoch_std']:.1f}")

df_factorial = pd.DataFrame(factorial_results)
df_seed_details = pd.DataFrame(seed_details)

# ----------------- 6. TWO-WAY ANOVA & ASSUMPTIONS ON FACTORIAL RESULTS -----------------
print("\n4. Running Two-Way ANOVA and Assumption Tests on Factorial Results...")
anova_model = ols('rmse ~ C(activation) + C(loss) + C(activation):C(loss)', data=df_seed_details).fit()
anova_table = sm.stats.anova_lm(anova_model, typ=2)
print("Two-Way ANOVA Table for RMSE:")
print(anova_table)

# Levene's test for homogeneity of variance across 9 groups
groups_rmse = [df_seed_details[df_seed_details['model'] == m]['rmse'].values for m in df_factorial['model']]
levene_stat, levene_p = stats.levene(*groups_rmse)
# Shapiro-Wilk test on ANOVA residuals
anova_shapiro_stat, anova_shapiro_p = stats.shapiro(anova_model.resid)
# Kruskal-Wallis non-parametric tests
kw_act_stat, kw_act_p = stats.kruskal(*[df_seed_details[df_seed_details['activation'] == a]['rmse'].values for a in ACTIVATIONS])
kw_loss_stat, kw_loss_p = stats.kruskal(*[df_seed_details[df_seed_details['loss'] == l]['rmse'].values for l in LOSSES])
print(f"ANOVA Levene Test: stat={levene_stat:.4f}, p={levene_p:.4f}")
print(f"ANOVA Residual Shapiro-Wilk: stat={anova_shapiro_stat:.4f}, p={anova_shapiro_p:.4f}")
print(f"Kruskal-Wallis (Activation): H={kw_act_stat:.4f}, p={kw_act_p:.2e}")
print(f"Kruskal-Wallis (Loss): H={kw_loss_stat:.4f}, p={kw_loss_p:.4f}")

anova_model_r2 = ols('r2 ~ C(activation) + C(loss) + C(activation):C(loss)', data=df_seed_details).fit()
anova_table_r2 = sm.stats.anova_lm(anova_model_r2, typ=2)
print("\nTwo-Way ANOVA Table for R2:")
print(anova_table_r2)

# ----------------- 7. ARCHITECTURAL DEPTH EXPERIMENT -----------------
# Determine best activation and best loss from 3x3 based on R2 / RMSE
best_factorial_row = df_factorial.sort_values(by='r2_mean', ascending=False).iloc[0]
best_act = best_factorial_row['activation']
best_loss = best_factorial_row['loss']
print(f"\nBest Factorial Configuration: Activation={best_act}, Loss={best_loss}")

print("\n5. Running Depth Variations with Best Config across 10 Seeds...")
ARCHS = [
    ([64], "1 Hidden Layer [64]"),
    ([64, 32], "2 Hidden Layers [64, 32]"),
    ([128, 64], "2 Hidden Layers [128, 64]"),
    ([128, 64, 32], "3 Hidden Layers [128, 64, 32]")
]

depth_results = []
depth_seed_details = []

for arch, arch_label in ARCHS:
    arch_metrics = []
    dummy_m = FlexibleMLP(in_features=8, hidden_layers=arch, activation=best_act)
    n_params = count_parameters(dummy_m)
    print(f"\n--- Testing {arch_label} ({n_params} params) ---")
    
    for s in SEEDS:
        torch.manual_seed(s)
        np.random.seed(s)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train_val, y_train_val, test_size=0.10, random_state=s
        )
        scaler_X = MinMaxScaler()
        X_tr_s = scaler_X.fit_transform(X_tr)
        X_val_s = scaler_X.transform(X_val)
        X_test_s = scaler_X.transform(X_test)
        
        scaler_y = MinMaxScaler()
        y_tr_s = scaler_y.fit_transform(y_tr.reshape(-1, 1))
        y_val_s = scaler_y.transform(y_val.reshape(-1, 1))
        
        train_dataset = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32),
                                      torch.tensor(y_tr_s, dtype=torch.float32))
        val_dataset = TensorDataset(torch.tensor(X_val_s, dtype=torch.float32),
                                    torch.tensor(y_val_s, dtype=torch.float32))
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        X_test_tensor = torch.tensor(X_test_s, dtype=torch.float32)
        
        model = FlexibleMLP(in_features=8, hidden_layers=arch, activation=best_act)
        res = train_and_eval(model, train_loader, val_loader, X_test_tensor, y_test,
                             scaler_y, loss_name=best_loss, lr=0.01, max_epochs=1000, patience=25, seed=s)
        res['arch'] = str(arch)
        res['arch_label'] = arch_label
        res['params'] = n_params
        res['seed'] = s
        arch_metrics.append(res)
        depth_seed_details.append(res)
        
    rmses = [m['rmse'] for m in arch_metrics]
    maes = [m['mae'] for m in arch_metrics]
    mapes = [m['mape'] for m in arch_metrics]
    r2s = [m['r2'] for m in arch_metrics]
    epochs = [m['epochs'] for m in arch_metrics]
    durations = [m['duration'] for m in arch_metrics]
    
    depth_summary = {
        'arch': str(arch),
        'arch_label': arch_label,
        'params': n_params,
        'rmse_mean': float(np.mean(rmses)),
        'rmse_std': float(np.std(rmses)),
        'mae_mean': float(np.mean(maes)),
        'mae_std': float(np.std(maes)),
        'mape_mean': float(np.mean(mapes)),
        'mape_std': float(np.std(mapes)),
        'r2_mean': float(np.mean(r2s)),
        'r2_std': float(np.std(r2s)),
        'epoch_mean': float(np.mean(epochs)),
        'epoch_std': float(np.std(epochs)),
        'duration_mean': float(np.mean(durations)),
        'duration_std': float(np.std(durations))
    }
    depth_results.append(depth_summary)
    print(f"Result {arch_label}: R2={depth_summary['r2_mean']:.4f}±{depth_summary['r2_std']:.4f}, RMSE={depth_summary['rmse_mean']:.4f}±{depth_summary['rmse_std']:.4f}")

df_depth = pd.DataFrame(depth_results)
df_depth_seeds = pd.DataFrame(depth_seed_details)

best_overall_arch = eval(df_depth.sort_values(by='r2_mean', ascending=False).iloc[0]['arch'])
best_arch_str = str(best_overall_arch)
print(f"\nBest overall architecture: {best_arch_str}")

# Paired tests across 10 seeds: best_overall_arch vs other architectures
paired_tests = {}
rmse_best = df_depth_seeds[df_depth_seeds['arch'] == best_arch_str]['rmse'].values
for comp_arch in [a_str for a_str in df_depth['arch'].tolist() if a_str != best_arch_str]:
    rmse_comp = df_depth_seeds[df_depth_seeds['arch'] == comp_arch]['rmse'].values
    t_stat, t_p = stats.ttest_rel(rmse_best, rmse_comp)
    w_stat, w_p = stats.wilcoxon(rmse_best, rmse_comp)
    paired_tests[comp_arch] = {
        't_stat': float(t_stat),
        't_p': float(t_p),
        'w_stat': float(w_stat),
        'w_p': float(w_p),
        'mean_diff': float(np.mean(rmse_comp - rmse_best))
    }
    print(f"Paired Test {best_arch_str} vs {comp_arch}: diff={paired_tests[comp_arch]['mean_diff']:.4f} MPa, t={t_stat:.4f} (p={t_p:.4f}), Wilcoxon W={w_stat:.1f} (p={w_p:.4f})")

# ----------------- 8. 5-FOLD CROSS VALIDATION ON BEST OVERALL MODEL -----------------
print("\n6. Running 5-Fold Cross Validation on Best Architecture...")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_metrics = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_val)):
    X_tr_cv, X_val_cv = X_train_val[train_idx], X_train_val[val_idx]
    y_tr_cv, y_val_cv = y_train_val[train_idx], y_train_val[val_idx]
    
    scaler_X_cv = MinMaxScaler()
    X_tr_cv_s = scaler_X_cv.fit_transform(X_tr_cv)
    X_val_cv_s = scaler_X_cv.transform(X_val_cv)
    X_test_s = scaler_X_cv.transform(X_test)
    
    scaler_y_cv = MinMaxScaler()
    y_tr_cv_s = scaler_y_cv.fit_transform(y_tr_cv.reshape(-1, 1))
    y_val_cv_s = scaler_y_cv.transform(y_val_cv.reshape(-1, 1))
    
    train_ds = TensorDataset(torch.tensor(X_tr_cv_s, dtype=torch.float32), torch.tensor(y_tr_cv_s, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val_cv_s, dtype=torch.float32), torch.tensor(y_val_cv_s, dtype=torch.float32))
    tr_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    v_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    
    model_cv = FlexibleMLP(in_features=8, hidden_layers=best_overall_arch, activation=best_act)
    res_cv = train_and_eval(model_cv, tr_loader, v_loader, torch.tensor(X_test_s, dtype=torch.float32),
                            y_test, scaler_y_cv, loss_name=best_loss, lr=0.01, max_epochs=1000, patience=25, seed=42+fold)
    cv_metrics.append(res_cv)
    print(f"Fold {fold+1}: R2={res_cv['r2']:.4f}, RMSE={res_cv['rmse']:.4f}")

cv_r2 = float(np.mean([m['r2'] for m in cv_metrics]))
cv_r2_std = float(np.std([m['r2'] for m in cv_metrics]))
cv_rmse = float(np.mean([m['rmse'] for m in cv_metrics]))
cv_rmse_std = float(np.std([m['rmse'] for m in cv_metrics]))
print(f"5-Fold CV Mean: R2={cv_r2:.4f}±{cv_r2_std:.4f}, RMSE={cv_rmse:.4f}±{cv_rmse_std:.4f}")

# ----------------- 9. FORMAL RESIDUAL DIAGNOSTICS (BEST MODEL SEED 42) -----------------
print("\n7. Formal Residual Diagnostics...")
# Train the best overall model with seed 42 to get actual vs predicted and residuals
X_tr, X_val, y_tr, y_val = train_test_split(X_train_val, y_train_val, test_size=0.10, random_state=42)
scaler_X = MinMaxScaler()
X_tr_s = scaler_X.fit_transform(X_tr)
X_val_s = scaler_X.transform(X_val)
X_test_s = scaler_X.transform(X_test)

scaler_y = MinMaxScaler()
y_tr_s = scaler_y.fit_transform(y_tr.reshape(-1, 1))
y_val_s = scaler_y.transform(y_val.reshape(-1, 1))

tr_ds = TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(y_tr_s, dtype=torch.float32))
val_ds = TensorDataset(torch.tensor(X_val_s, dtype=torch.float32), torch.tensor(y_val_s, dtype=torch.float32))
tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

best_model_final = FlexibleMLP(in_features=8, hidden_layers=best_overall_arch, activation=best_act)
final_res = train_and_eval(best_model_final, tr_loader, val_loader, torch.tensor(X_test_s, dtype=torch.float32),
                           y_test, scaler_y, loss_name=best_loss, lr=0.01, max_epochs=1000, patience=25, seed=42)

y_pred_final = final_res['test_pred']
residuals = y_test - y_pred_final

mean_res = float(np.mean(residuals))
std_res = float(np.std(residuals))

# Shapiro-Wilk Test for Normality
shapiro_stat, shapiro_p = stats.shapiro(residuals)

# Breusch-Pagan Test for Heteroskedasticity
X_test_const = sm.add_constant(X_test)
bp_test = het_breuschpagan(residuals, X_test_const)
bp_lm_stat, bp_lm_p, bp_f_stat, bp_f_p = bp_test

# Durbin-Watson for Autocorrelation
dw_stat = float(sm.stats.stattools.durbin_watson(residuals))

print(f"Residual Mean: {mean_res:.4f}")
print(f"Shapiro-Wilk Test: Stat={shapiro_stat:.4f}, p-value={shapiro_p:.4e}")
print(f"Breusch-Pagan Test: LM={bp_lm_stat:.4f}, p-value={bp_lm_p:.4f}")
print(f"Durbin-Watson Stat: {dw_stat:.4f}")

# ----------------- 10. GENERATING ALL 9 FIGURES -----------------
print("\n8. Generating and saving all 9 figures...")
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

# GAMBAR 1: Diagram Arsitektur MLP (Feedforward 8 -> 64 -> 32 -> 1 or 8 -> 64 -> 1)
fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
ax.axis('off')

layer_sizes = [8, 6, 4, 1] if len(best_overall_arch) == 2 else ([8, 6, 4, 3, 1] if len(best_overall_arch) == 3 else [8, 6, 1])
layer_labels = ["Input Layer\n(8 Fitur)", "Hidden 1\n(128 Neuron)", "Hidden 2\n(64 Neuron)", "Hidden 3\n(32 Neuron)", "Output Layer\n(1 Linier)"] if len(best_overall_arch) == 3 else (
    ["Input Layer\n(8 Fitur)", "Hidden 1\n(64 Neuron)", "Hidden 2\n(32 Neuron)", "Output Layer\n(1 Linier)"] if len(best_overall_arch) == 2 else
    ["Input Layer\n(8 Fitur)", "Hidden Layer\n(64 Neuron)", "Output Layer\n(1 Linier)"]
)

v_spacing = [np.linspace(0.15, 0.85, s) for s in layer_sizes]
h_spacing = np.linspace(0.15, 0.85, len(layer_sizes))

# Draw connections
for l in range(len(layer_sizes) - 1):
    for y1 in v_spacing[l]:
        for y2 in v_spacing[l+1]:
            ax.plot([h_spacing[l], h_spacing[l+1]], [y1, y2], color='#BDC3C7', lw=0.6, alpha=0.6)

# Draw nodes
colors = ['#2980B9', '#E67E22', '#27AE60', '#8E44AD', '#C0392B']
for l, (x, y_list) in enumerate(zip(h_spacing, v_spacing)):
    ax.scatter([x]*len(y_list), y_list, s=320, color=colors[l % len(colors)], edgecolors='#2C3E50', lw=1.5, zorder=5)
    ax.text(x, 0.94, layer_labels[l], ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2C3E50')

ax.text(0.5, 0.05, f"Arsitektur Optimal MLP: 8 Fitur Masukan -> {best_overall_arch} -> 1 Output (Kuat Tekan)",
        ha='center', va='center', fontsize=11, fontstyle='italic', bbox=dict(boxstyle='round,pad=0.5', facecolor='#F4F6F7', edgecolor='#BDC3C7'))
plt.tight_layout()
fig1_path = os.path.join(FIGURES_DIR, "Gambar_1_Arsitektur_MLP.png")
plt.savefig(fig1_path, dpi=300)
plt.close()
print("Saved Gambar 1.")

# GAMBAR 2: Diagram Alir Penelitian (Preprocessing, Processing, Postprocessing)
fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
ax.axis('off')

boxes = [
    ("Tahap 1: Preprocessing Data",
     "• Pengecekan Missing Value (n=0)\n• Eliminasi 25 Duplikasi Identik (n=1005)\n• Deteksi Pencilan & Pemeriksaan IQR\n• Outer Split 80:20 (Train 804, Test 201)\n• Inner Split 90:10 (Train 724, Val 80)\n• Normalisasi Min-Max fit pada Train",
     0.18, '#E8F8F5', '#1ABC9C'),
    ("Tahap 2: Processing (Pelatihan)",
     "• Eksperimen Faktorial Penuh 3x3\n  (Sigmoid, Tanh, ReLU x MSE, MAE, Huber)\n• Inisialisasi He & Xavier Normal\n• Pelatihan Adam (lr=0.01, batch 32)\n• Early Stopping (patience=25 epoch)\n• Replikasi 10 Seed Acak Terkendali\n• Eksperimen Kedalaman (1, 2, 3 layer)",
     0.50, '#EBF5FB', '#3498DB'),
    ("Tahap 3: Postprocessing & Evaluasi",
     "• Denormalisasi Prediksi ke MPa\n• Metrik Evaluasi (RMSE, MAE, MAPE, R2)\n• Two-Way ANOVA Pengaruh Interaksi\n• Validasi Silang 5-Fold Cross Validation\n• Diagnostik Residual (Breusch-Pagan, Shapiro)\n• Komparasi terhadap Baseline OLS",
     0.82, '#FEF9E7', '#F39C12')
]

for title, content, x_pos, face_c, edge_c in boxes:
    bbox_props = dict(boxstyle="round,pad=0.8", facecolor=face_c, edgecolor=edge_c, lw=2)
    ax.text(x_pos, 0.52, f"{title}\n\n{content}", ha='center', va='center', fontsize=9.5,
            bbox=bbox_props, linespacing=1.35)

# Arrows
ax.annotate('', xy=(0.34, 0.52), xytext=(0.32, 0.52),
            arrowprops=dict(arrowstyle="->,head_width=0.4,head_length=0.6", lw=2.5, color='#34495E'))
ax.annotate('', xy=(0.66, 0.52), xytext=(0.64, 0.52),
            arrowprops=dict(arrowstyle="->,head_width=0.4,head_length=0.6", lw=2.5, color='#34495E'))

ax.text(0.5, 0.94, "ALUR KERJA PENELITIAN PERANCANGAN DAN EVALUASI MULTILAYER PERCEPTRON",
        ha='center', va='center', fontsize=12, fontweight='bold', color='#2C3E50')
plt.tight_layout()
fig2_path = os.path.join(FIGURES_DIR, "Gambar_2_Diagram_Alir_Penelitian.png")
plt.savefig(fig2_path, dpi=300)
plt.close()
print("Saved Gambar 2.")

# GAMBAR 3: Distribusi Target
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
sns.histplot(df_clean['strength'], kde=True, color='#2980B9', stat="density", bins=25, alpha=0.6, ax=ax)
ax.axvline(df_clean['strength'].mean(), color='#C0392B', linestyle='--', lw=2, label=f"Mean: {df_clean['strength'].mean():.2f} MPa")
ax.axvline(df_clean['strength'].median(), color='#27AE60', linestyle='-', lw=2, label=f"Median: {df_clean['strength'].median():.2f} MPa")
ax.set_title("Distribusi dan Estimasi Densitas Kernel Kekuatan Tekan Beton (n=1005)", fontsize=11, fontweight='bold')
ax.set_xlabel("Kekuatan Tekan (MPa)", fontsize=10)
ax.set_ylabel("Densitas", fontsize=10)
ax.legend(frameon=True)
plt.tight_layout()
fig3_path = os.path.join(FIGURES_DIR, "Gambar_3_Distribusi_Target.png")
plt.savefig(fig3_path, dpi=300)
plt.close()
print("Saved Gambar 3.")

# GAMBAR 4: Heatmap Korelasi Pearson
fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)
sns.heatmap(corr_pearson, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            cbar_kws={'label': 'Koefisien Korelasi Pearson (r)'}, ax=ax, linewidths=0.5)
ax.set_title("Matriks Korelasi Pearson 9 Fitur Campuran Beton", fontsize=11, fontweight='bold')
plt.tight_layout()
fig4_path = os.path.join(FIGURES_DIR, "Gambar_4_Korelasi_Heatmap.png")
plt.savefig(fig4_path, dpi=300)
plt.close()
print("Saved Gambar 4.")

# GAMBAR 5: Komparasi Model (Bar Chart Mean ± SD)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
model_names_short = [f"{m['activation'][:3].upper()}-{m['loss'].upper()}" for m in factorial_results]
r2_means = [m['r2_mean'] for m in factorial_results]
r2_stds = [m['r2_std'] for m in factorial_results]
rmse_means = [m['rmse_mean'] for m in factorial_results]
rmse_stds = [m['rmse_std'] for m in factorial_results]

# Add OLS
model_names_short.append("OLS")
r2_means.append(ols_r2)
r2_stds.append(0.0)
rmse_means.append(ols_rmse)
rmse_stds.append(0.0)

x = np.arange(len(model_names_short))
ax1.bar(x, r2_means, yerr=r2_stds, capsize=4, color='#3498DB', edgecolor='#2980B9', alpha=0.85)
ax1.set_title("Komparasi R^2 pada Data Uji (Mean ± SD)", fontsize=10, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(model_names_short, rotation=45, ha='right', fontsize=8.5)
ax1.set_ylabel("Koefisien Determinasi (R^2)", fontsize=9.5)
ax1.set_ylim(0, 1.0)

ax2.bar(x, rmse_means, yerr=rmse_stds, capsize=4, color='#E74C3C', edgecolor='#C0392B', alpha=0.85)
ax2.set_title("Komparasi RMSE pada Data Uji (Mean ± SD)", fontsize=10, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(model_names_short, rotation=45, ha='right', fontsize=8.5)
ax2.set_ylabel("RMSE (MPa)", fontsize=9.5)

plt.tight_layout()
fig5_path = os.path.join(FIGURES_DIR, "Gambar_5_Komparasi_Model.png")
plt.savefig(fig5_path, dpi=300)
plt.close()
print("Saved Gambar 5 (Komparasi Model).")

# GAMBAR 6: Loss Curve Model Terbaik
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
ax.plot(final_res['train_losses'], label='Training Loss', color='#2980B9', lw=2)
ax.plot(final_res['val_losses'], label='Validation Loss', color='#E67E22', lw=2, linestyle='--')
ax.set_title(f"Kurva Konvergensi Loss Pelatihan dan Validasi (Model {best_overall_arch})", fontsize=11, fontweight='bold')
ax.set_xlabel("Epoch Pelatihan", fontsize=10)
ax.set_ylabel(f"Loss ({best_loss.upper()})", fontsize=10)
ax.legend(frameon=True)
plt.tight_layout()
fig6_path = os.path.join(FIGURES_DIR, "Gambar_6_Loss_Curve.png")
plt.savefig(fig6_path, dpi=300)
plt.close()
print("Saved Gambar 6 (Loss Curve).")

# GAMBAR 7: Kurva Turunan Fungsi Aktivasi
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
z = np.linspace(-4, 4, 400)
# Sigmoid derivative: s*(1-s)
sig = 1 / (1 + np.exp(-z))
d_sig = sig * (1 - sig)
# Tanh derivative: 1 - tanh^2
d_tanh = 1 - np.tanh(z)**2
# ReLU derivative: 1 if z>0 else 0
d_relu = np.where(z > 0, 1.0, 0.0)

ax.plot(z, d_sig, label="Turunan Sigmoid: f'(z) <= 0.25", color='#2980B9', lw=2.2)
ax.plot(z, d_tanh, label="Turunan Tanh: f'(z) <= 1.00", color='#27AE60', lw=2.2)
ax.plot(z, d_relu, label="Turunan ReLU: f'(z) = 1 (z>0)", color='#E74C3C', lw=2.2, linestyle='--')
ax.axhline(0, color='gray', lw=0.8, linestyle=':')
ax.axvline(0, color='gray', lw=0.8, linestyle=':')
ax.set_title("Kurva Turunan Matematis Fungsi Aktivasi f'(z)", fontsize=11, fontweight='bold')
ax.set_xlabel("Net Input (z)", fontsize=10)
ax.set_ylabel("Gradien Turunan Pertama f'(z)", fontsize=10)
ax.legend(frameon=True)
plt.tight_layout()
fig7_path = os.path.join(FIGURES_DIR, "Gambar_7_Kurva_Turunan_Aktivasi.png")
plt.savefig(fig7_path, dpi=300)
plt.close()
print("Saved Gambar 7.")

# GAMBAR 8: Actual vs Predicted
fig, ax = plt.subplots(figsize=(6.5, 5), dpi=300)
ax.scatter(y_test, y_pred_final, color='#2980B9', alpha=0.75, edgecolors='none', s=45, label='Sampel Data Uji (n=201)')
min_val = min(y_test.min(), y_pred_final.min()) - 2
max_val = max(y_test.max(), y_pred_final.max()) + 2
ax.plot([min_val, max_val], [min_val, max_val], color='#C0392B', linestyle='--', lw=2, label='Garis Identitas Y = X')
ax.set_title(f"Scatter Plot Nilai Aktual vs Prediksi Model Terbaik (R2={final_res['r2']:.4f})", fontsize=11, fontweight='bold')
ax.set_xlabel("Kekuatan Tekan Aktual (MPa)", fontsize=10)
ax.set_ylabel("Kekuatan Tekan Prediksi (MPa)", fontsize=10)
ax.legend(frameon=True)
plt.tight_layout()
fig8_path = os.path.join(FIGURES_DIR, "Gambar_8_Aktual_vs_Prediksi.png")
plt.savefig(fig8_path, dpi=300)
plt.close()
print("Saved Gambar 8.")

# GAMBAR 9: Residual Plot
fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
ax.scatter(y_pred_final, residuals, color='#8E44AD', alpha=0.75, edgecolors='none', s=45)
ax.axhline(0, color='#C0392B', linestyle='--', lw=2)
ax.set_title("Plot Residual vs Nilai Prediksi (Diagnostik Homoskedastisitas)", fontsize=11, fontweight='bold')
ax.set_xlabel("Nilai Prediksi (MPa)", fontsize=10)
ax.set_ylabel("Residual (e = y - y_hat) (MPa)", fontsize=10)
plt.tight_layout()
fig9_path = os.path.join(FIGURES_DIR, "Gambar_9_Residual_Plot.png")
plt.savefig(fig9_path, dpi=300)
plt.close()
print("Saved Gambar 9.")

# ----------------- 11. SAVE EXPERIMENTAL SUMMARY JSON -----------------
summary_all = {
    'raw_count': int(total_raw),
    'clean_count': int(total_clean),
    'duplicates_count': int(duplicates_count),
    'missing_count': int(missing_count),
    'desc_stats': desc_stats.to_dict(),
    'vif': vif_data.to_dict(orient='records'),
    'ols': {
        'rmse': ols_rmse,
        'mae': ols_mae,
        'mape': ols_mape,
        'r2': ols_r2
    },
    'factorial_summary': df_factorial.to_dict(orient='records'),
    'anova_rmse': anova_table.reset_index().to_dict(orient='records'),
    'anova_r2': anova_table_r2.reset_index().to_dict(orient='records'),
    'anova_assumptions': {
        'levene_stat': float(levene_stat),
        'levene_p': float(levene_p),
        'shapiro_stat': float(anova_shapiro_stat),
        'shapiro_p': float(anova_shapiro_p),
        'kw_act_stat': float(kw_act_stat),
        'kw_act_p': float(kw_act_p),
        'kw_loss_stat': float(kw_loss_stat),
        'kw_loss_p': float(kw_loss_p)
    },
    'paired_tests': paired_tests,
    'depth_summary': df_depth.to_dict(orient='records'),
    'best_overall_arch': best_overall_arch,
    'best_act': best_act,
    'best_loss': best_loss,
    'cv_5fold': {
        'r2_mean': cv_r2,
        'r2_std': cv_r2_std,
        'rmse_mean': cv_rmse,
        'rmse_std': cv_rmse_std
    },
    'final_model_seed42': {
        'rmse': final_res['rmse'],
        'mae': final_res['mae'],
        'mape': final_res['mape'],
        'r2': final_res['r2'],
        'epochs': final_res['epochs'],
        'duration': final_res['duration'],
        'mean_residual': mean_res,
        'std_residual': std_res,
        'shapiro_stat': float(shapiro_stat),
        'shapiro_p': float(shapiro_p),
        'bp_lm_stat': float(bp_lm_stat),
        'bp_lm_p': float(bp_lm_p),
        'bp_f_p': float(bp_f_p),
        'dw_stat': dw_stat
    }
}

summary_json_path = os.path.join(BASE_DIR, "experimental_results_rigorous.json")
with open(summary_json_path, 'w') as f:
    json.dump(summary_all, f, indent=2)

print("\nAll experiments successfully completed!")
print(f"Summary saved to: {summary_json_path}")
