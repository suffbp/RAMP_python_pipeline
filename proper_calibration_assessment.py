"""
PROPER CALIBRATION ASSESSMENT FOR LOGISTIC REGRESSION
======================================================

Addresses Reviewer #2's Concern:
- ✅ Calibration intercept & slope (NOT Platt scaling)
- ✅ Bootstrap optimism correction
- ✅ Reports uncorrected AND corrected estimates
- ✅ Proper calibration plots
- ✅ No post-hoc recalibration (reserved for external validation)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

# -----------------------
# Plotting style (safe)
# -----------------------
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except Exception:
    plt.style.use('ggplot')
sns.set_palette("husl")

# ==================================================================
# CONFIGURATION
# ==================================================================
DATA_FILE = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/RAMP_master.csv")
OUTPUT_DIR = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/calibration_assessment")

# Clinical predictors
CLINICAL_PREDICTORS = [
    'agecat',
    'risk_depression_any',
    'risk_anemia_any',
    'frid_opioids_any',
    'frid_oral_hypoglycaemics_any',
    'frid_antihistamines_any',
    'lone',
    'isol',
    'p6fallcat'
]

# IMU predictors (corrected - no turn features)
IMU_PREDICTORS = [
    'si_domfrqgy',
    'si_bnd051gy',
    'st_bnd005ac',
    'st_dur_s'
]

OUTCOME = 'anyfall'

# Bootstrap parameters
N_BOOTSTRAP = 1000
RANDOM_STATE = 42

# Calibration plot parameters
N_BINS = 10  # Number of risk bins for calibration plot

# ==================================================================


def load_data():
    """Load and prepare data, simple median imputation for predictors, drop NA outcomes."""
    print("="*70)
    print("LOADING DATA")
    print("="*70)
    
    df = pd.read_csv(DATA_FILE)
    print(f"\nLoaded: {len(df)} participants")
    
    # Extract features
    X_clinical = df[CLINICAL_PREDICTORS].copy()
    X_imu = df[IMU_PREDICTORS].copy()
    y = df[OUTCOME].copy()

    # Ensure numeric 0/1 for outcome
    y = pd.to_numeric(y, errors='coerce')

    # Handle missing predictors via median within-column
    for col in X_clinical.columns:
        if X_clinical[col].isna().any():
            X_clinical[col] = pd.to_numeric(X_clinical[col], errors='coerce')
            X_clinical[col].fillna(X_clinical[col].median(), inplace=True)
    
    for col in X_imu.columns:
        if X_imu[col].isna().any():
            X_imu[col] = pd.to_numeric(X_imu[col], errors='coerce')
            X_imu[col].fillna(X_imu[col].median(), inplace=True)
    
    # Remove missing outcomes
    mask = ~y.isna()
    X_clinical = X_clinical[mask].reset_index(drop=True)
    X_imu = X_imu[mask].reset_index(drop=True)
    y = y[mask].astype(int).reset_index(drop=True)
    
    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    
    print(f"\n✓ Final sample: {len(y)} participants")
    print(f"  Falls: {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"  Clinical features: {len(CLINICAL_PREDICTORS)}")
    print(f"  IMU features: {len(IMU_PREDICTORS)}")
    print(f"  EPV: {y.sum() / len(X_combined.columns):.1f}")
    
    return X_clinical, X_imu, X_combined, y


def calculate_calibration_slope_intercept(y_true, y_pred_proba, n_boot=100):
    """
    Calculate calibration slope and intercept via logistic regression:
      logit(P(Y=1)) = intercept + slope * logit(pred)
    Returns slope, intercept and bootstrap SEs.
    
    FIXED: Changed penalty='none' to penalty=None
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba, dtype=float)

    # Clip probabilities to avoid logit under/overflow
    y_pred_proba_clipped = np.clip(y_pred_proba, 1e-15, 1 - 1e-15)
    logit_pred = np.log(y_pred_proba_clipped / (1 - y_pred_proba_clipped)).reshape(-1, 1)
    
    # Unpenalized logistic regression for calibration parameters
    # FIXED: penalty=None instead of penalty='none'
    cal_model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    cal_model.fit(logit_pred, y_true)
    
    slope = float(cal_model.coef_[0][0])
    intercept = float(cal_model.intercept_[0])
    
    # Bootstrap SEs (robust and simple)
    boot_slopes, boot_intercepts = [], []
    rng = np.random.default_rng(seed=RANDOM_STATE)
    n = len(y_true)
    idx = np.arange(n)

    for i in range(n_boot):
        bs_idx = rng.choice(idx, size=n, replace=True)
        # FIXED: penalty=None instead of penalty='none'
        cal_boot = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
        cal_boot.fit(logit_pred[bs_idx], y_true[bs_idx])
        boot_slopes.append(cal_boot.coef_[0][0])
        boot_intercepts.append(cal_boot.intercept_[0])
    
    slope_se = float(np.std(boot_slopes, ddof=1))
    intercept_se = float(np.std(boot_intercepts, ddof=1))
    
    return slope, intercept, slope_se, intercept_se


def bootstrap_optimism_correction(X, y, n_bootstrap=1000, verbose=True):
    """
    Bootstrap optimism correction (Harrell's method) for slope, intercept, Brier, AUC.
    """
    if verbose:
        print(f"\n  Running {n_bootstrap} bootstrap iterations...")
    
    # Fit on original data for apparent performance
    scaler_orig = StandardScaler()
    X_scaled_orig = scaler_orig.fit_transform(X)
    
    model_orig = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, random_state=RANDOM_STATE)
    model_orig.fit(X_scaled_orig, y)
    
    y_pred_orig = model_orig.predict_proba(X_scaled_orig)[:, 1]
    
    apparent_slope, apparent_intercept, _, _ = calculate_calibration_slope_intercept(y, y_pred_orig)
    apparent_brier = brier_score_loss(y, y_pred_orig)
    apparent_auc = roc_auc_score(y, y_pred_orig)
    
    # Bootstrap loop
    optimism_slopes = []
    optimism_intercepts = []
    optimism_briers = []
    optimism_aucs = []
    
    n = len(y)
    base_idx = np.arange(n)

    for i in range(n_bootstrap):
        if verbose and (i + 1) % 200 == 0:
            print(f"    Progress: {i+1}/{n_bootstrap}")
        
        # Bootstrap sample
        indices = resample(base_idx, n_samples=n, replace=True, random_state=i)
        X_boot = X.iloc[indices]
        y_boot = y.iloc[indices]
        
        # Fit on bootstrap
        scaler_boot = StandardScaler()
        X_boot_scaled = scaler_boot.fit_transform(X_boot)
        
        model_boot = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, random_state=i)
        model_boot.fit(X_boot_scaled, y_boot)
        
        # Apparent performance (bootstrap sample)
        y_pred_boot_apparent = model_boot.predict_proba(X_boot_scaled)[:, 1]
        slope_apparent, intercept_apparent, _, _ = calculate_calibration_slope_intercept(
            y_boot, y_pred_boot_apparent
        )
        brier_apparent = brier_score_loss(y_boot, y_pred_boot_apparent)
        auc_apparent = roc_auc_score(y_boot, y_pred_boot_apparent)
        
        # Test performance (original data using the bootstrap-fitted model)
        X_orig_scaled_boot = scaler_boot.transform(X)
        y_pred_orig_test = model_boot.predict_proba(X_orig_scaled_boot)[:, 1]
        slope_test, intercept_test, _, _ = calculate_calibration_slope_intercept(
            y, y_pred_orig_test
        )
        brier_test = brier_score_loss(y, y_pred_orig_test)
        auc_test = roc_auc_score(y, y_pred_orig_test)
        
        # Optimism = apparent - test
        optimism_slopes.append(slope_apparent - slope_test)
        optimism_intercepts.append(intercept_apparent - intercept_test)
        optimism_briers.append(brier_apparent - brier_test)
        optimism_aucs.append(auc_apparent - auc_test)
    
    # Mean optimism
    mean_optimism_slope = float(np.mean(optimism_slopes))
    mean_optimism_intercept = float(np.mean(optimism_intercepts))
    mean_optimism_brier = float(np.mean(optimism_briers))
    mean_optimism_auc = float(np.mean(optimism_aucs))
    
    # Optimism-corrected = apparent - optimism
    corrected_slope = apparent_slope - mean_optimism_slope
    corrected_intercept = apparent_intercept - mean_optimism_intercept
    corrected_brier = apparent_brier - mean_optimism_brier
    corrected_auc = apparent_auc - mean_optimism_auc
    
    if verbose:
        print(f"  ✓ Bootstrap complete")
    
    return {
        'apparent_slope': apparent_slope,
        'apparent_intercept': apparent_intercept,
        'apparent_brier': apparent_brier,
        'apparent_auc': apparent_auc,
        'optimism_slope': mean_optimism_slope,
        'optimism_intercept': mean_optimism_intercept,
        'optimism_brier': mean_optimism_brier,
        'optimism_auc': mean_optimism_auc,
        'corrected_slope': corrected_slope,
        'corrected_intercept': corrected_intercept,
        'corrected_brier': corrected_brier,
        'corrected_auc': corrected_auc,
        'slope_optimism_samples': optimism_slopes,
        'intercept_optimism_samples': optimism_intercepts
    }


def create_calibration_plot(y_true, y_pred_proba, model_name, output_dir, 
                           cal_slope, cal_intercept, corrected_slope, corrected_intercept):
    """
    Create calibration plot: 45° line, binned observed, smoothed curve, text box of metrics.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Bin predictions (fixed-width bins)
    bins = np.linspace(0, 1, N_BINS + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    observed_props = []
    bin_counts = []
    
    for i in range(N_BINS):
        left = bins[i]
        right = bins[i+1]
        mask = (y_pred_proba >= left) & (y_pred_proba < right) if i < N_BINS-1 else (y_pred_proba >= left) & (y_pred_proba <= right)
        if mask.sum() > 0:
            observed_props.append(y_true[mask].mean())
            bin_counts.append(int(mask.sum()))
        else:
            observed_props.append(np.nan)
            bin_counts.append(0)
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect calibration', alpha=0.7)
    
    # Observed (binned)
    valid = ~np.isnan(observed_props)
    valid_centers = np.array(bin_centers)[valid]
    valid_props = np.array(observed_props)[valid]
    valid_counts = np.array(bin_counts)[valid]
    
    sizes = (valid_counts * 3).clip(min=10)
    ax.scatter(valid_centers, valid_props, s=sizes, alpha=0.6, 
               color='#E63946', edgecolors='black', linewidth=1,
               label='Observed (binned)', zorder=3)
    
    # Smooth (Savitzky–Golay on binned points, when enough bins exist)
    from scipy.signal import savgol_filter
    if len(valid_centers) >= 5:
        sort_idx = np.argsort(valid_centers)
        x_sorted = valid_centers[sort_idx]
        y_sorted = valid_props[sort_idx]
        # window must be odd and >= 3
        window = min(7, len(x_sorted) if len(x_sorted) % 2 == 1 else len(x_sorted) - 1)
        if window >= 3:
            y_smooth = savgol_filter(y_sorted, window_length=window, polyorder=2)
            ax.plot(x_sorted, y_smooth, color='#06A77D', linewidth=3, 
                    label='Smooth (Savgol)', zorder=2)
    
    # Calibration metrics text
    textstr = (
        f'Calibration Slope:\n'
        f'  Uncorrected: {cal_slope:.3f}\n'
        f'  Optimism-corrected: {corrected_slope:.3f}\n\n'
        f'Calibration Intercept:\n'
        f'  Uncorrected: {cal_intercept:.3f}\n'
        f'  Optimism-corrected: {corrected_intercept:.3f}'
    )
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props, family='monospace')
    
    ax.set_xlabel('Predicted Probability', fontsize=14, fontweight='bold')
    ax.set_ylabel('Observed Proportion', fontsize=14, fontweight='bold')
    ax.set_title(f'Calibration Plot: {model_name}', fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    # Distribution of predictions
    ax2 = ax.inset_axes([0.1, 0.02, 0.8, 0.08])
    ax2.hist(y_pred_proba, bins=50, color='gray', alpha=0.5, edgecolor='black')
    ax2.set_xlim([0, 1])
    ax2.set_yticks([])
    ax2.set_xlabel('Predicted Probability Distribution', fontsize=8)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    
    plt.tight_layout()
    filename = f"calibration_plot_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved: {filename}")
    plt.close()


def analyze_model_calibration(X, y, model_name, output_dir):
    """
    Complete calibration analysis for a model:
      Fit -> apparent calibration -> bootstrap optimism correction -> plot -> return metrics
    """
    print("\n" + "="*70)
    print(f"CALIBRATION ANALYSIS: {model_name}")
    print("="*70)
    
    # Fit model on full data
    print("\n1. Fitting model on complete dataset...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_scaled, y)
    
    y_pred_proba = model.predict_proba(X_scaled)[:, 1]
    
    # Apparent performance
    print("\n2. Calculating apparent calibration metrics...")
    slope, intercept, slope_se, intercept_se = calculate_calibration_slope_intercept(y, y_pred_proba)
    brier = brier_score_loss(y, y_pred_proba)
    logloss = log_loss(y, y_pred_proba)
    auc = roc_auc_score(y, y_pred_proba)
    
    print(f"   Calibration slope: {slope:.3f} (SE: {slope_se:.3f})")
    print(f"   Calibration intercept: {intercept:.3f} (SE: {intercept_se:.3f})")
    print(f"   Brier score: {brier:.4f}")
    print(f"   AUC: {auc:.4f}")
    
    # Bootstrap optimism correction
    print("\n3. Bootstrap optimism correction...")
    boot_results = bootstrap_optimism_correction(X, y, N_BOOTSTRAP, verbose=True)
    
    print(f"\n   Optimism estimates:")
    print(f"     Slope optimism: {boot_results['optimism_slope']:+.3f}")
    print(f"     Intercept optimism: {boot_results['optimism_intercept']:+.3f}")
    print(f"     Brier optimism: {boot_results['optimism_brier']:+.4f}")
    print(f"     AUC optimism: {boot_results['optimism_auc']:+.4f}")
    
    print(f"\n   Optimism-corrected estimates:")
    print(f"     Slope: {boot_results['corrected_slope']:.3f} "
          f"(uncorrected: {slope:.3f})")
    print(f"     Intercept: {boot_results['corrected_intercept']:.3f} "
          f"(uncorrected: {intercept:.3f})")
    print(f"     Brier: {boot_results['corrected_brier']:.4f} "
          f"(uncorrected: {brier:.4f})")
    print(f"     AUC: {boot_results['corrected_auc']:.4f} "
          f"(uncorrected: {auc:.4f})")
    
    # Calibration plot
    print("\n4. Creating calibration plot...")
    create_calibration_plot(
        y, y_pred_proba, model_name, output_dir,
        slope, intercept,
        boot_results['corrected_slope'],
        boot_results['corrected_intercept']
    )
    
    return {
        'model_name': model_name,
        'n_features': X.shape[1],
        'n_events': int(y.sum()),
        'epv': float(y.sum() / X.shape[1]),
        'auc_apparent': float(auc),
        'auc_corrected': float(boot_results['corrected_auc']),
        'auc_optimism': float(boot_results['optimism_auc']),
        'brier_apparent': float(brier),
        'brier_corrected': float(boot_results['corrected_brier']),
        'brier_optimism': float(boot_results['optimism_brier']),
        'logloss_apparent': float(logloss),
        'slope_apparent': float(slope),
        'slope_se': float(slope_se),
        'slope_corrected': float(boot_results['corrected_slope']),
        'slope_optimism': float(boot_results['optimism_slope']),
        'intercept_apparent': float(intercept),
        'intercept_se': float(intercept_se),
        'intercept_corrected': float(boot_results['corrected_intercept']),
        'intercept_optimism': float(boot_results['optimism_intercept']),
        'y_pred_proba': y_pred_proba
    }


def create_comparison_plots(results_clin, results_comb, output_dir):
    """Create side-by-side bar charts comparing slope, intercept, and Brier (apparent vs corrected), plus optimism bars."""
    print("\n" + "="*70)
    print("CREATING COMPARISON VISUALIZATIONS")
    print("="*70)
    
    # 1. Calibration metrics comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    models = ['Clinical', 'Combined']
    
    # Calibration slope
    slopes_apparent = [results_clin['slope_apparent'], results_comb['slope_apparent']]
    slopes_corrected = [results_clin['slope_corrected'], results_comb['slope_corrected']]
    
    x = np.arange(len(models))
    width = 0.35
    
    axes[0].bar(x - width/2, slopes_apparent, width, label='Uncorrected', 
                color='#E63946', alpha=0.8, edgecolor='black')
    axes[0].bar(x + width/2, slopes_corrected, width, label='Optimism-corrected',
                color='#06A77D', alpha=0.8, edgecolor='black')
    axes[0].axhline(1.0, color='black', linestyle='--', linewidth=2, alpha=0.7,
                    label='Ideal (slope=1)')
    axes[0].set_ylabel('Calibration Slope', fontsize=12, fontweight='bold')
    axes[0].set_title('Calibration Slope', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Calibration intercept
    intercepts_apparent = [results_clin['intercept_apparent'], results_comb['intercept_apparent']]
    intercepts_corrected = [results_clin['intercept_corrected'], results_comb['intercept_corrected']]
    
    axes[1].bar(x - width/2, intercepts_apparent, width, label='Uncorrected',
                color='#E63946', alpha=0.8, edgecolor='black')
    axes[1].bar(x + width/2, intercepts_corrected, width, label='Optimism-corrected',
                color='#06A77D', alpha=0.8, edgecolor='black')
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=2, alpha=0.7,
                    label='Ideal (intercept=0)')
    axes[1].set_ylabel('Calibration Intercept', fontsize=12, fontweight='bold')
    axes[1].set_title('Calibration Intercept', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    # Brier score
    briers_apparent = [results_clin['brier_apparent'], results_comb['brier_apparent']]
    briers_corrected = [results_clin['brier_corrected'], results_comb['brier_corrected']]
    
    axes[2].bar(x - width/2, briers_apparent, width, label='Uncorrected',
                color='#E63946', alpha=0.8, edgecolor='black')
    axes[2].bar(x + width/2, briers_corrected, width, label='Optimism-corrected',
                color='#06A77D', alpha=0.8, edgecolor='black')
    axes[2].set_ylabel('Brier Score', fontsize=12, fontweight='bold')
    axes[2].set_title('Brier Score (lower is better)', fontsize=14, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models)
    axes[2].legend()
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'calibration_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: calibration_metrics_comparison.png")
    plt.close()
    
    # 2. Optimism values
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ['Slope', 'Intercept', 'Brier', 'AUC']
    clin_optimism = [
        results_clin['slope_optimism'],
        results_clin['intercept_optimism'],
        results_clin['brier_optimism'],
        results_clin['auc_optimism']
    ]
    comb_optimism = [
        results_comb['slope_optimism'],
        results_comb['intercept_optimism'],
        results_comb['brier_optimism'],
        results_comb['auc_optimism']
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    ax.bar(x - width/2, clin_optimism, width, label='Clinical',
           color='#E63946', alpha=0.8, edgecolor='black')
    ax.bar(x + width/2, comb_optimism, width, label='Combined',
           color='#06A77D', alpha=0.8, edgecolor='black')
    ax.axhline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax.set_ylabel('Optimism (Apparent - Test)', fontsize=12, fontweight='bold')
    ax.set_title('Bootstrap Optimism Estimates', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'optimism_estimates.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: optimism_estimates.png")
    plt.close()


def save_results_table(results_clin, results_comb, output_dir):
    """Save comprehensive results table to CSV and a formatted text table for manuscripts."""
    print("\n" + "="*70)
    print("SAVING RESULTS TABLE")
    print("="*70)
    
    results_df = pd.DataFrame([
        {
            'Model': 'Clinical',
            'N_Features': results_clin['n_features'],
            'N_Events': results_clin['n_events'],
            'EPV': f"{results_clin['epv']:.1f}",
            'AUC_Apparent': f"{results_clin['auc_apparent']:.4f}",
            'AUC_Corrected': f"{results_clin['auc_corrected']:.4f}",
            'AUC_Optimism': f"{results_clin['auc_optimism']:+.4f}",
            'Brier_Apparent': f"{results_clin['brier_apparent']:.4f}",
            'Brier_Corrected': f"{results_clin['brier_corrected']:.4f}",
            'Brier_Optimism': f"{results_clin['brier_optimism']:+.4f}",
            'Slope_Apparent': f"{results_clin['slope_apparent']:.3f}",
            'Slope_Corrected': f"{results_clin['slope_corrected']:.3f}",
            'Slope_Optimism': f"{results_clin['slope_optimism']:+.3f}",
            'Intercept_Apparent': f"{results_clin['intercept_apparent']:.3f}",
            'Intercept_Corrected': f"{results_clin['intercept_corrected']:.3f}",
            'Intercept_Optimism': f"{results_clin['intercept_optimism']:+.3f}"
        },
        {
            'Model': 'Combined',
            'N_Features': results_comb['n_features'],
            'N_Events': results_comb['n_events'],
            'EPV': f"{results_comb['epv']:.1f}",
            'AUC_Apparent': f"{results_comb['auc_apparent']:.4f}",
            'AUC_Corrected': f"{results_comb['auc_corrected']:.4f}",
            'AUC_Optimism': f"{results_comb['auc_optimism']:+.4f}",
            'Brier_Apparent': f"{results_comb['brier_apparent']:.4f}",
            'Brier_Corrected': f"{results_comb['brier_corrected']:.4f}",
            'Brier_Optimism': f"{results_comb['brier_optimism']:+.4f}",
            'Slope_Apparent': f"{results_comb['slope_apparent']:.3f}",
            'Slope_Corrected': f"{results_comb['slope_corrected']:.3f}",
            'Slope_Optimism': f"{results_comb['slope_optimism']:+.3f}",
            'Intercept_Apparent': f"{results_comb['intercept_apparent']:.3f}",
            'Intercept_Corrected': f"{results_comb['intercept_corrected']:.3f}",
            'Intercept_Optimism': f"{results_comb['intercept_optimism']:+.3f}"
        }
    ])
    
    output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_dir / 'calibration_results.csv', index=False)
    print("  ✓ Saved: calibration_results.csv")
    
    # Also save formatted table for manuscript
    with open(output_dir / 'calibration_table_formatted.txt', 'w') as f:
        f.write("="*80 + "\n")
        f.write("CALIBRATION ASSESSMENT RESULTS\n")
        f.write("="*80 + "\n\n")
        
        f.write("Table: Model Calibration Metrics\n")
        f.write("-"*80 + "\n\n")
        
        f.write(f"{'Metric':<30} {'Clinical':<20} {'Combined':<20} {'Δ':<10}\n")
        f.write("-"*80 + "\n")
        
        # Discrimination
        f.write("\nDISCRIMINATION:\n")
        f.write(f"{'AUC (apparent)':<30} "
                f"{results_clin['auc_apparent']:.4f}{'':>16} "
                f"{results_comb['auc_apparent']:.4f}{'':>16} "
                f"{results_comb['auc_apparent']-results_clin['auc_apparent']:+.4f}\n")
        f.write(f"{'AUC (corrected)':<30} "
                f"{results_clin['auc_corrected']:.4f}{'':>16} "
                f"{results_comb['auc_corrected']:.4f}{'':>16} "
                f"{results_comb['auc_corrected']-results_clin['auc_corrected']:+.4f}\n")
        
        # Calibration
        f.write("\nCALIBRATION:\n")
        f.write(f"{'Brier score (apparent)':<30} "
                f"{results_clin['brier_apparent']:.4f}{'':>16} "
                f"{results_comb['brier_apparent']:.4f}{'':>16} "
                f"{results_comb['brier_apparent']-results_clin['brier_apparent']:+.4f}\n")
        f.write(f"{'Brier score (corrected)':<30} "
                f"{results_clin['brier_corrected']:.4f}{'':>16} "
                f"{results_comb['brier_corrected']:.4f}{'':>16} "
                f"{results_comb['brier_corrected']-results_clin['brier_corrected']:+.4f}\n")
        
        f.write(f"{'Cal slope (apparent)':<30} "
                f"{results_clin['slope_apparent']:.3f}{'':>17} "
                f"{results_comb['slope_apparent']:.3f}{'':>17} "
                f"{results_comb['slope_apparent']-results_clin['slope_apparent']:+.3f}\n")
        f.write(f"{'Cal slope (corrected)':<30} "
                f"{results_clin['slope_corrected']:.3f}{'':>17} "
                f"{results_comb['slope_corrected']:.3f}{'':>17} "
                f"{results_comb['slope_corrected']-results_clin['slope_corrected']:+.3f}\n")
        
        f.write(f"{'Cal intercept (apparent)':<30} "
                f"{results_clin['intercept_apparent']:.3f}{'':>17} "
                f"{results_comb['intercept_apparent']:.3f}{'':>17} "
                f"{results_comb['intercept_apparent']-results_clin['intercept_apparent']:+.3f}\n")
        f.write(f"{'Cal intercept (corrected)':<30} "
                f"{results_clin['intercept_corrected']:.3f}{'':>17} "
                f"{results_comb['intercept_corrected']:.3f}{'':>17} "
                f"{results_comb['intercept_corrected']-results_clin['intercept_corrected']:+.3f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("\nINTERPRETATION:\n")
        f.write("-"*80 + "\n")
        f.write("Calibration slope: Should be ≈1.0 (well-calibrated)\n")
        f.write("  <1.0 suggests predictions too extreme (overfitting)\n")
        f.write("  >1.0 suggests predictions too moderate\n\n")
        f.write("Calibration intercept: Should be ≈0.0 (well-calibrated)\n")
        f.write("  <0 suggests systematic under-prediction\n")
        f.write("  >0 suggests systematic over-prediction\n\n")
        f.write("Brier score: Overall accuracy (lower is better)\n")
        f.write("Optimism correction: Adjusts for overfitting on training data\n")
        f.write("  Corrected estimates more realistic for external validation\n")
    
    print("  ✓ Saved: calibration_table_formatted.txt")


def main():
    """Main analysis pipeline."""
    print("\n" + "#"*70)
    print("PROPER CALIBRATION ASSESSMENT")
    print("#"*70)
    print("\nCorrect method for logistic regression:")
    print("  ✅ Calibration intercept & slope (NOT Platt scaling)")
    print("  ✅ Bootstrap optimism correction")
    print("  ✅ No post-hoc recalibration (reserved for external validation)")
    print("#"*70)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    X_clinical, X_imu, X_combined, y = load_data()
    
    # Analyze clinical model
    results_clin = analyze_model_calibration(X_clinical, y, "Clinical", OUTPUT_DIR)
    
    # Analyze combined model
    results_comb = analyze_model_calibration(X_combined, y, "Combined", OUTPUT_DIR)
    
    # Create comparison plots
    create_comparison_plots(results_clin, results_comb, OUTPUT_DIR)
    
    # Save results table
    save_results_table(results_clin, results_comb, OUTPUT_DIR)
    
    # Final summary
    print("\n" + "="*70)
    print("CALIBRATION ASSESSMENT COMPLETE")
    print("="*70)
    
    print("\n" + "-"*70)
    print("SUMMARY: Clinical Model")
    print("-"*70)
    print(f"  Calibration slope (apparent): {results_clin['slope_apparent']:.3f}")
    print(f"  Calibration slope (corrected): {results_clin['slope_corrected']:.3f}")
    print(f"  Calibration intercept (apparent): {results_clin['intercept_apparent']:.3f}")
    print(f"  Calibration intercept (corrected): {results_clin['intercept_corrected']:.3f}")
    print(f"  Brier score (apparent): {results_clin['brier_apparent']:.4f}")
    print(f"  Brier score (corrected): {results_clin['brier_corrected']:.4f}")
    
    print("\n" + "-"*70)
    print("SUMMARY: Combined Model")
    print("-"*70)
    print(f"  Calibration slope (apparent): {results_comb['slope_apparent']:.3f}")
    print(f"  Calibration slope (corrected): {results_comb['slope_corrected']:.3f}")
    print(f"  Calibration intercept (apparent): {results_comb['intercept_apparent']:.3f}")
    print(f"  Calibration intercept (corrected): {results_comb['intercept_corrected']:.3f}")
    print(f"  Brier score (apparent): {results_comb['brier_apparent']:.4f}")
    print(f"  Brier score (corrected): {results_comb['brier_corrected']:.4f}")
    
    print("\n" + "-"*70)
    print("INTERPRETATION")
    print("-"*70)
    
    # Slope interpretation
    if results_comb['slope_corrected'] < 0.9:
        slope_interp = "Predictions more extreme than observed (overfitting)"
    elif results_comb['slope_corrected'] > 1.1:
        slope_interp = "Predictions more moderate than observed"
    else:
        slope_interp = "Well-calibrated"
    print(f"  Calibration slope: {slope_interp}")
    
    # Intercept interpretation
    if abs(results_comb['intercept_corrected']) < 0.1:
        intercept_interp = "Minimal systematic bias"
    elif results_comb['intercept_corrected'] < 0:
        intercept_interp = "Systematic under-prediction"
    else:
        intercept_interp = "Systematic over-prediction"
    print(f"  Calibration intercept: {intercept_interp}")
    
    # Brier interpretation (no hard cut points; just a rough guide)
    if results_comb['brier_corrected'] < 0.20:
        brier_interp = "Excellent overall accuracy"
    elif results_comb['brier_corrected'] < 0.25:
        brier_interp = "Acceptable overall accuracy"
    else:
        brier_interp = "Poor overall accuracy"
    print(f"  Brier score: {brier_interp}")
    
    print(f"\n✓ All results saved to: {OUTPUT_DIR}")
    print("\nFiles created:")
    print("  • calibration_plot_clinical.png")
    print("  • calibration_plot_combined.png")
    print("  • calibration_metrics_comparison.png")
    print("  • optimism_estimates.png")
    print("  • calibration_results.csv")
    print("  • calibration_table_formatted.txt")


if __name__ == "__main__":
    main()