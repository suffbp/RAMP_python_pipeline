"""
Complete Validation Script with Calibration Assessment
=======================================================
Ready-to-run script with all functions integrated.
Configured to use top 5 IMU predictors.

Author: Brian Suffoletto
Date: 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, classification_report,
                             confusion_matrix, precision_recall_curve, auc,
                             brier_score_loss, log_loss)
from sklearn.calibration import calibration_curve
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

# ==================================================================
# CONFIGURATION
# ==================================================================
DATA_FILE = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/RAMP_master.csv")
OUTPUT_DIR = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/validation")

OUTCOME = 'anyfall'

# Clinical predictors
CLINICAL_PREDICTORS = [
    'agecat', 'risk_depression_any', 'risk_anemia_any',
    'frid_opioids_any', 'frid_oral_hypoglycaemics_any',
    'frid_antihistamines_any', 'lone', 'isol', 'p6fallcat'
]

# Top 5 IMU predictors (FINAL SELECTION)
SELECTED_IMU_FEATURES = [
    'si_domfrqgy',
    'st_bnd005ac',
    'si_bnd051gy',
    'trn_rmsacc',
    'st_dur_s',
    'trn_meanacc',
]

VIF_THRESHOLD = 10.0
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
N_BOOTSTRAP = 1000

# ==================================================================
# MODEL PIPELINE
# ==================================================================
def make_model():
    """Create modeling pipeline with imputation, scaling, and logistic regression"""
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.2,
            class_weight="balanced", max_iter=5000, random_state=42
        ))
    ])

# ==================================================================
# CALIBRATION FUNCTIONS
# ==================================================================

def calculate_calibration_slope(y_true, y_pred_proba):
    """
    Calculate calibration slope using logistic regression.
    Slope = 1.0 is ideal (perfect calibration)
    Slope < 1.0 suggests overfitting
    """
    epsilon = 1e-15
    y_pred_proba = np.clip(y_pred_proba, epsilon, 1 - epsilon)
    logit = np.log(y_pred_proba / (1 - y_pred_proba))
    
    X = logit.reshape(-1, 1)
    lr = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    lr.fit(X, y_true)
    
    slope = lr.coef_[0][0]
    intercept = lr.intercept_[0]
    
    return slope, intercept


def apply_platt_scaling(y_train, y_pred_proba_train, y_pred_proba_test=None):
    """Apply Platt scaling (sigmoid recalibration) to predicted probabilities"""
    epsilon = 1e-15
    y_pred_proba_train = np.clip(y_pred_proba_train, epsilon, 1 - epsilon)
    logit_train = np.log(y_pred_proba_train / (1 - y_pred_proba_train))
    
    platt_model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    platt_model.fit(logit_train.reshape(-1, 1), y_train)
    
    if y_pred_proba_test is not None:
        y_pred_proba_test = np.clip(y_pred_proba_test, epsilon, 1 - epsilon)
        logit_test = np.log(y_pred_proba_test / (1 - y_pred_proba_test))
        calibrated_proba = platt_model.predict_proba(logit_test.reshape(-1, 1))[:, 1]
    else:
        calibrated_proba = platt_model.predict_proba(logit_train.reshape(-1, 1))[:, 1]
    
    return calibrated_proba, platt_model


def plot_calibration_curve(y_true, y_pred_proba, y_pred_proba_calibrated=None,
                           n_bins=10, strategy='quantile', model_name='Model',
                           output_path=None):
    """Create calibration plot with 10 quantile bins"""
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_pred_proba, n_bins=n_bins, strategy=strategy
    )
    
    brier_uncal = brier_score_loss(y_true, y_pred_proba)
    slope_uncal, _ = calculate_calibration_slope(y_true, y_pred_proba)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Perfect calibration')
    
    ax.plot(mean_predicted_value, fraction_of_positives, 's-', 
            markersize=10, linewidth=2.5, label=f'{model_name} (uncalibrated)',
            color='#E63946')
    
    if y_pred_proba_calibrated is not None:
        fraction_of_positives_cal, mean_predicted_value_cal = calibration_curve(
            y_true, y_pred_proba_calibrated, n_bins=n_bins, strategy=strategy
        )
        brier_cal = brier_score_loss(y_true, y_pred_proba_calibrated)
        slope_cal, _ = calculate_calibration_slope(y_true, y_pred_proba_calibrated)
        
        ax.plot(mean_predicted_value_cal, fraction_of_positives_cal, 'o-',
                markersize=10, linewidth=2.5, label=f'{model_name} (Platt scaled)',
                color='#06A77D')
    
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('Mean Predicted Probability', fontsize=14)
    ax.set_ylabel('Observed Event Fraction', fontsize=14)
    ax.set_title(f'Calibration Plot ({n_bins} {strategy} bins)', fontsize=16, fontweight='bold')
    ax.grid(alpha=0.3)
    ax.legend(loc='upper left', fontsize=12)
    
    metrics_text = f'Uncalibrated:\n  Brier Score: {brier_uncal:.4f}\n  Cal. Slope: {slope_uncal:.3f}'
    if y_pred_proba_calibrated is not None:
        metrics_text += f'\n\nCalibrated:\n  Brier Score: {brier_cal:.4f}\n  Cal. Slope: {slope_cal:.3f}'
    
    ax.text(0.65, 0.15, metrics_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    # Calculate metrics by bin
    bins = pd.qcut(y_pred_proba, q=n_bins, duplicates='drop') if strategy == 'quantile' else \
           pd.cut(y_pred_proba, bins=n_bins)
    
    metrics_by_bin = []
    for i, (bin_label, group) in enumerate(pd.DataFrame({'y_true': y_true, 
                                                          'y_pred': y_pred_proba,
                                                          'bin': bins}).groupby('bin')):
        metrics_by_bin.append({
            'bin': i + 1,
            'bin_range': str(bin_label),
            'n': len(group),
            'mean_predicted': group['y_pred'].mean(),
            'observed_fraction': group['y_true'].mean(),
            'calibration_error': abs(group['y_pred'].mean() - group['y_true'].mean())
        })
    
    metrics_df = pd.DataFrame(metrics_by_bin)
    
    return fig, metrics_df


def assess_calibration(y_true, y_pred_proba, model_name='Model', 
                       apply_platt=False, output_dir=None):
    """Comprehensive calibration assessment"""
    results = {'model_name': model_name}
    
    results['brier_score'] = brier_score_loss(y_true, y_pred_proba)
    results['log_loss'] = log_loss(y_true, y_pred_proba)
    
    slope, intercept = calculate_calibration_slope(y_true, y_pred_proba)
    results['calibration_slope'] = slope
    results['calibration_intercept'] = intercept
    
    needs_calibration = slope < 1.0 and apply_platt
    results['platt_scaling_applied'] = needs_calibration
    
    y_pred_calibrated = None
    if needs_calibration:
        print(f"  [info] Calibration slope ({slope:.3f}) < 1.0 → Applying Platt scaling")
        y_pred_calibrated, platt_model = apply_platt_scaling(y_true, y_pred_proba)
        
        results['brier_score_calibrated'] = brier_score_loss(y_true, y_pred_calibrated)
        results['log_loss_calibrated'] = log_loss(y_true, y_pred_calibrated)
        slope_cal, intercept_cal = calculate_calibration_slope(y_true, y_pred_calibrated)
        results['calibration_slope_calibrated'] = slope_cal
        results['calibration_intercept_calibrated'] = intercept_cal
        
        print(f"  After Platt scaling:")
        print(f"    Brier score: {results['brier_score']:.4f} → {results['brier_score_calibrated']:.4f}")
        print(f"    Calibration slope: {slope:.3f} → {slope_cal:.3f}")
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_path = output_dir / f'calibration_plot_{model_name.lower().replace(" ", "_")}.png'
        
        fig, metrics_df = plot_calibration_curve(
            y_true, y_pred_proba, y_pred_calibrated,
            n_bins=10, strategy='quantile', model_name=model_name,
            output_path=plot_path
        )
        
        metrics_path = output_dir / f'calibration_metrics_by_bin_{model_name.lower().replace(" ", "_")}.csv'
        metrics_df.to_csv(metrics_path, index=False)
        
        print(f"  ✓ Saved: {plot_path.name}")
        print(f"  ✓ Saved: {metrics_path.name}")
    
    return results, y_pred_calibrated


def print_calibration_summary(results):
    """Print formatted calibration summary"""
    print(f"\nCalibration Assessment: {results['model_name']}")
    print("=" * 60)
    print(f"  Brier Score:       {results['brier_score']:.4f}")
    print(f"  Log Loss:          {results['log_loss']:.4f}")
    print(f"  Calibration Slope: {results['calibration_slope']:.3f}")
    
    if results['brier_score'] < 0.25:
        print(f"  ✓ Brier score < 0.25 (acceptable calibration)")
    else:
        print(f"  ⚠️ Brier score ≥ 0.25 (poor calibration)")
    
    if 0.9 <= results['calibration_slope'] <= 1.1:
        print(f"  ✓ Calibration slope ≈ 1.0 (well-calibrated)")
    elif results['calibration_slope'] < 0.9:
        print(f"  ⚠️ Calibration slope < 0.9 (suggests overfitting)")
    else:
        print(f"  ⚠️ Calibration slope > 1.1 (suggests underfitting)")
    
    if results.get('platt_scaling_applied'):
        print(f"\n  Platt Scaling Applied:")
        print(f"    Brier Score:       {results['brier_score_calibrated']:.4f} "
              f"(Δ = {results['brier_score_calibrated'] - results['brier_score']:+.4f})")
        print(f"    Calibration Slope: {results['calibration_slope_calibrated']:.3f} "
              f"(Δ = {results['calibration_slope_calibrated'] - results['calibration_slope']:+.3f})")

# ==================================================================
# UTILITY FUNCTIONS
# ==================================================================

def sanitize_feature_list(wanted, available_cols):
    """Return only features that exist"""
    present = [c for c in wanted if c in available_cols]
    missing = [c for c in wanted if c not in available_cols]
    return present, missing


def compute_vif_df(X_df):
    """Compute VIF on median-imputed copy"""
    Xv = X_df.copy()
    for c in Xv.columns:
        if Xv[c].isna().any():
            Xv[c] = Xv[c].fillna(Xv[c].median())
    arr = Xv.values
    cols = Xv.columns.tolist()
    vif_values = [variance_inflation_factor(arr, i) for i in range(arr.shape[1])]
    out = pd.DataFrame({"Feature": cols, "VIF": vif_values}).sort_values("VIF", ascending=False)
    return out

# ==================================================================
# STEP 1: LOAD DATA
# ==================================================================

def load_data():
    """Load and prepare data"""
    print("\n" + "#"*70)
    print("FALL RISK PREDICTION: VALIDATION WITH CALIBRATION ASSESSMENT")
    print("#"*70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*70)
    print("STEP 1: Loading Data")
    print("="*70)

    df = pd.read_csv(DATA_FILE)
    print(f"✓ Loaded: {len(df)} rows")

    required = [OUTCOME] + CLINICAL_PREDICTORS
    missing_req = [c for c in required if c not in df.columns]
    if missing_req:
        raise ValueError(f"Missing required columns: {missing_req}")

    imu_present, imu_missing = sanitize_feature_list(SELECTED_IMU_FEATURES, df.columns)
    if imu_missing:
        print(f"[warn] IMU features not found and skipped: {imu_missing}")
    if not imu_present:
        raise ValueError("No IMU features available after sanitization.")
    
    print(f"\nSelected IMU features ({len(imu_present)}):")
    for feat in imu_present:
        print(f"  • {feat}")

    X_clinical = df[CLINICAL_PREDICTORS].copy()
    X_imu = df[imu_present].copy()
    y = df[OUTCOME].copy()

    mask = ~y.isna()
    X_clinical = X_clinical.loc[mask].reset_index(drop=True)
    X_imu = X_imu.loc[mask].reset_index(drop=True)
    y = y.loc[mask].astype(int).reset_index(drop=True)

    print(f"\n✓ Final sample: {len(y)} complete cases")
    print(f"  Falls: {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"  Non-falls: {(~y.astype(bool)).sum()} ({(~y.astype(bool)).mean()*100:.1f}%)")

    return X_clinical, X_imu, y

# ==================================================================
# STEP 2: VIF CHECK
# ==================================================================

def check_vif(X_clinical, X_imu):
    """Check for multicollinearity using VIF"""
    print("\n" + "="*70)
    print("STEP 2: Multicollinearity Check (VIF)")
    print("="*70)

    X_all = pd.concat([X_clinical, X_imu], axis=1)
    vif_df = compute_vif_df(X_all)
    vif_df.to_csv(OUTPUT_DIR / 'vif_results.csv', index=False)

    print("\nVariance Inflation Factors:")
    print(f"  {'Feature':<35} {'VIF':>10}")
    print(f"  {'-'*35} {'-'*10}")
    for _, r in vif_df.iterrows():
        flag = "⚠️" if r['VIF'] > VIF_THRESHOLD else "✓"
        print(f"  {flag} {r['Feature']:<33} {r['VIF']:>10.2f}")

    high_vif = vif_df[vif_df['VIF'] > VIF_THRESHOLD]
    if len(high_vif) > 0:
        print(f"\n⚠️  {len(high_vif)} feature(s) exceed VIF threshold of {VIF_THRESHOLD}")
    else:
        print(f"\n✓ All features have acceptable VIF (< {VIF_THRESHOLD})")

    return vif_df

# ==================================================================
# STEP 3: CROSS-VALIDATED MODEL PERFORMANCE
# ==================================================================

def evaluate_models(X_clinical, X_imu, y):
    """Evaluate clinical-only, IMU-only, and combined models"""
    print("\n" + "="*70)
    print("STEP 3: Cross-Validated Model Performance")
    print("="*70)

    cv = CV
    
    # Clinical-only
    print("\n[1] Clinical-only model:")
    model_clin = make_model()
    auc_clin = cross_val_score(model_clin, X_clinical, y, cv=cv, scoring='roc_auc')
    print(f"  AUC: {auc_clin.mean():.4f} (SD: {auc_clin.std():.4f})")
    print(f"  Fold AUCs: {[f'{x:.3f}' for x in auc_clin]}")
    
    # IMU-only
    print("\n[2] IMU-only model:")
    model_imu = make_model()
    auc_imu = cross_val_score(model_imu, X_imu, y, cv=cv, scoring='roc_auc')
    print(f"  AUC: {auc_imu.mean():.4f} (SD: {auc_imu.std():.4f})")
    print(f"  Fold AUCs: {[f'{x:.3f}' for x in auc_imu]}")
    
    # Combined
    print("\n[3] Combined (Clinical + IMU) model:")
    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    model_comb = make_model()
    auc_comb = cross_val_score(model_comb, X_combined, y, cv=cv, scoring='roc_auc')
    print(f"  AUC: {auc_comb.mean():.4f} (SD: {auc_comb.std():.4f})")
    print(f"  Fold AUCs: {[f'{x:.3f}' for x in auc_comb]}")
    print(f"  Improvement over clinical: +{auc_comb.mean() - auc_clin.mean():.4f}")
    
    # Statistical comparison
    from scipy.stats import wilcoxon
    try:
        stat, pval = wilcoxon(auc_comb, auc_clin)
        print(f"  Wilcoxon test p-value: {pval:.4f}")
    except:
        print(f"  [Note: Could not perform statistical test]")
    
    results = pd.DataFrame({
        'Model': ['Clinical', 'IMU', 'Combined'],
        'Mean_AUC': [auc_clin.mean(), auc_imu.mean(), auc_comb.mean()],
        'SD_AUC': [auc_clin.std(), auc_imu.std(), auc_comb.std()],
        'Min_AUC': [auc_clin.min(), auc_imu.min(), auc_comb.min()],
        'Max_AUC': [auc_clin.max(), auc_imu.max(), auc_comb.max()]
    })
    results.to_csv(OUTPUT_DIR / 'cv_performance_comparison.csv', index=False)
    print(f"\n✓ Saved: cv_performance_comparison.csv")
    
    return results

# ==================================================================
# STEP 4: BOOTSTRAP VALIDATION
# ==================================================================

def bootstrap_validation(X_clinical, X_imu, y, n_bootstrap=N_BOOTSTRAP):
    """Bootstrap validation of combined model"""
    print("\n" + "="*70)
    print("STEP 4: Bootstrap Validation")
    print("="*70)
    print(f"\nRunning {n_bootstrap} bootstrap iterations...")

    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    model = make_model()
    auc_scores = []

    n = len(y)
    for i in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        oob = np.setdiff1d(np.arange(n), np.unique(idx))
        
        if len(oob) < 10:
            continue

        Xb = X_combined.iloc[idx]
        yb = y.iloc[idx]
        Xo = X_combined.iloc[oob]
        yo = y.iloc[oob]

        model.fit(Xb, yb)
        p = model.predict_proba(Xo)[:, 1]
        auc_scores.append(roc_auc_score(yo, p))

        if (i+1) % 200 == 0:
            print(f"  Progress: {i+1}/{n_bootstrap}")

    auc_mean = float(np.mean(auc_scores))
    ci_l = float(np.percentile(auc_scores, 2.5))
    ci_u = float(np.percentile(auc_scores, 97.5))

    print(f"\n✓ Bootstrap AUC: {auc_mean:.4f} (95% CI: {ci_l:.4f}–{ci_u:.4f})")
    
    boot_df = pd.DataFrame({'auc': auc_scores})
    boot_df.to_csv(OUTPUT_DIR / 'bootstrap_auc_scores.csv', index=False)
    print(f"✓ Saved: bootstrap_auc_scores.csv")

    return auc_scores, auc_mean, ci_l, ci_u

# ==================================================================
# STEP 5: VISUALIZATIONS
# ==================================================================

def create_visualizations(X_clinical, X_imu, y):
    """Create ROC curves, coefficient plots, confusion matrix"""
    print("\n" + "="*70)
    print("STEP 5: Creating Visualizations")
    print("="*70)

    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    cv = CV

    # Get cross-validated predictions
    model_clin = make_model()
    model_comb = make_model()
    
    y_prob_clin = cross_val_predict(model_clin, X_clinical, y, cv=cv, method='predict_proba')[:, 1]
    y_prob_comb = cross_val_predict(model_comb, X_combined, y, cv=cv, method='predict_proba')[:, 1]

    # ROC curves
    fpr_clin, tpr_clin, _ = roc_curve(y, y_prob_clin)
    fpr_comb, tpr_comb, thr_comb = roc_curve(y, y_prob_comb)
    auc_clin = auc(fpr_clin, tpr_clin)
    auc_comb = auc(fpr_comb, tpr_comb)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.plot(fpr_comb, tpr_comb, lw=3, label=f'Combined (AUC = {auc_comb:.3f})', color='#06A77D')
    ax.plot(fpr_clin, tpr_clin, lw=3, linestyle='--', label=f'Clinical only (AUC = {auc_clin:.3f})', color='#E63946')
    ax.plot([0,1], [0,1], 'k--', lw=2, alpha=0.3)
    ax.set_xlim([0,1])
    ax.set_ylim([0,1.05])
    ax.set_xlabel('False Positive Rate', fontsize=14)
    ax.set_ylabel('True Positive Rate', fontsize=14)
    ax.set_title('ROC Curve: Fall Risk Prediction', fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: roc_curve.png")

    # Fit full model for coefficients
    model_comb.fit(X_combined, y)
    coef = model_comb.named_steps['clf'].coef_.ravel()
    cols = X_combined.columns.tolist()
    
    coef_df = pd.DataFrame({
        'feature': cols,
        'coefficient': coef,
        'abs_coefficient': np.abs(coef),
        'odds_ratio': np.exp(coef)
    }).sort_values('abs_coefficient', ascending=False)
    
    coef_df.to_csv(OUTPUT_DIR / 'model_coefficients.csv', index=False)
    print("  ✓ Saved: model_coefficients.csv")

    # Coefficient plot (IMU features only)
    imu_coef = coef_df[coef_df['feature'].isin(X_imu.columns)].sort_values('coefficient')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#E63946' if c < 0 else '#06A77D' for c in imu_coef['coefficient']]
    ax.barh(imu_coef['feature'], imu_coef['coefficient'], color=colors, alpha=0.85)
    ax.axvline(0, color='k', lw=1)
    ax.set_xlabel('Standardized Coefficient', fontsize=14)
    ax.set_title('IMU Feature Importance', fontsize=16, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'feature_coefficients.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: feature_coefficients.png")

    # Confusion matrix at Youden threshold
    youden_idx = np.argmax(tpr_comb - fpr_comb)
    thr_opt = thr_comb[youden_idx]
    y_pred = (y_prob_comb >= thr_opt).astype(int)
    cm = confusion_matrix(y, y_pred)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                square=True, linewidths=2, linecolor='white',
                annot_kws={'size': 18, 'weight': 'bold'})
    ax.set_xlabel('Predicted', fontsize=14)
    ax.set_ylabel('Actual', fontsize=14)
    ax.set_title(f'Confusion Matrix (threshold = {thr_opt:.2f})', fontsize=16, fontweight='bold')
    ax.set_xticklabels(['No Fall', 'Fall'])
    ax.set_yticklabels(['No Fall', 'Fall'])
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: confusion_matrix.png")

    return y_prob_clin, y_prob_comb, thr_opt

# ==================================================================
# STEP 6: MODEL STATISTICS
# ==================================================================

def generate_model_statistics(X_clinical, X_imu, y, y_prob_comb, thr_opt):
    """Generate detailed model statistics"""
    print("\n" + "="*70)
    print("STEP 6: Model Statistics")
    print("="*70)

    y_pred = (y_prob_comb >= thr_opt).astype(int)
    report = classification_report(y, y_pred, output_dict=True)

    print(f"\nPerformance Metrics (Youden threshold = {thr_opt:.3f}):")
    print(f"  Sensitivity (Recall): {report['1']['recall']:.3f}")
    print(f"  Specificity:          {report['0']['recall']:.3f}")
    print(f"  PPV (Precision):      {report['1']['precision']:.3f}")
    print(f"  NPV:                  {report['0']['precision']:.3f}")
    print(f"  Accuracy:             {report['accuracy']:.3f}")
    print(f"  F1-Score:             {report['1']['f1-score']:.3f}")

    # Save detailed statistics
    stats_df = pd.DataFrame({
        'Metric': ['Sensitivity', 'Specificity', 'PPV', 'NPV', 'Accuracy', 'F1-Score', 'Threshold'],
        'Value': [
            report['1']['recall'],
            report['0']['recall'],
            report['1']['precision'],
            report['0']['precision'],
            report['accuracy'],
            report['1']['f1-score'],
            thr_opt
        ]
    })
    stats_df.to_csv(OUTPUT_DIR / 'performance_metrics.csv', index=False)
    print(f"\n✓ Saved: performance_metrics.csv")

    return report

# ==================================================================
# STEP 7: CALIBRATION ASSESSMENT
# ==================================================================

def assess_model_calibration(X_clinical, X_imu, y):
    """Comprehensive calibration assessment for both models"""
    print("\n" + "="*70)
    print("STEP 7: Calibration Assessment")
    print("="*70)

    cv = CV

    # Get cross-validated predictions
    print("\n[1] Clinical-only model:")
    model_clin = make_model()
    y_prob_clin = cross_val_predict(model_clin, X_clinical, y, cv=cv, method='predict_proba')[:, 1]
    
    results_clin, y_prob_clin_cal = assess_calibration(
        y, y_prob_clin,
        model_name='Clinical',
        apply_platt=True,
        output_dir=OUTPUT_DIR
    )
    print_calibration_summary(results_clin)

    # Combined model
    print("\n[2] Combined (Clinical + IMU) model:")
    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    model_comb = make_model()
    y_prob_comb = cross_val_predict(model_comb, X_combined, y, cv=cv, method='predict_proba')[:, 1]
    
    results_comb, y_prob_comb_cal = assess_calibration(
        y, y_prob_comb,
        model_name='Combined',
        apply_platt=True,
        output_dir=OUTPUT_DIR
    )
    print_calibration_summary(results_comb)

    # Comparison table
    print("\n" + "-"*70)
    print("Calibration Comparison:")
    print("-"*70)
    print(f"{'Metric':<30} {'Clinical':>12} {'Combined':>12} {'Δ':>12}")
    print("-"*70)
    print(f"{'Brier Score':<30} {results_clin['brier_score']:>12.4f} "
          f"{results_comb['brier_score']:>12.4f} "
          f"{results_comb['brier_score'] - results_clin['brier_score']:>+12.4f}")
    print(f"{'Log Loss':<30} {results_clin['log_loss']:>12.4f} "
          f"{results_comb['log_loss']:>12.4f} "
          f"{results_comb['log_loss'] - results_clin['log_loss']:>+12.4f}")
    print(f"{'Calibration Slope':<30} {results_clin['calibration_slope']:>12.3f} "
          f"{results_comb['calibration_slope']:>12.3f} "
          f"{results_comb['calibration_slope'] - results_clin['calibration_slope']:>+12.3f}")
    print("-"*70)

    # Save comparison
    calib_summary = pd.DataFrame([
        {
            'Model': 'Clinical',
            'Brier_Score': results_clin['brier_score'],
            'Log_Loss': results_clin['log_loss'],
            'Calibration_Slope': results_clin['calibration_slope'],
            'Platt_Scaling_Applied': results_clin['platt_scaling_applied']
        },
        {
            'Model': 'Combined',
            'Brier_Score': results_comb['brier_score'],
            'Log_Loss': results_comb['log_loss'],
            'Calibration_Slope': results_comb['calibration_slope'],
            'Platt_Scaling_Applied': results_comb['platt_scaling_applied']
        }
    ])
    
    calib_summary.to_csv(OUTPUT_DIR / 'calibration_summary.csv', index=False)
    print(f"\n✓ Saved: calibration_summary.csv")

    return results_clin, results_comb

# ==================================================================
# MAIN EXECUTION
# ==================================================================

def main():
    """Main execution function"""
    
    # Step 1: Load data
    X_clinical, X_imu, y = load_data()
    
    # Step 2: VIF check
    vif_df = check_vif(X_clinical, X_imu)
    
    # Step 3: Cross-validated performance
    cv_results = evaluate_models(X_clinical, X_imu, y)
    
    # Step 4: Bootstrap validation
    boot_scores, boot_mean, boot_ci_l, boot_ci_u = bootstrap_validation(X_clinical, X_imu, y)
    
    # Step 5: Visualizations
    y_prob_clin, y_prob_comb, thr_opt = create_visualizations(X_clinical, X_imu, y)
    
    # Step 6: Model statistics
    report = generate_model_statistics(X_clinical, X_imu, y, y_prob_comb, thr_opt)
    
    # Step 7: Calibration assessment
    results_clin, results_comb = assess_model_calibration(X_clinical, X_imu, y)
    
    # Final summary
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print(f"\nFinal Summary:")
    print(f"  Sample size: {len(y)} patients")
    print(f"  Fall rate: {y.mean()*100:.1f}%")
    print(f"  Clinical features: {len(X_clinical.columns)}")
    print(f"  IMU features: {len(X_imu.columns)}")
    
    print(f"\nDiscrimination:")
    print(f"  Clinical AUC: {cv_results.loc[0, 'Mean_AUC']:.4f}")
    print(f"  Combined AUC: {cv_results.loc[2, 'Mean_AUC']:.4f}")
    print(f"  Improvement: +{cv_results.loc[2, 'Mean_AUC'] - cv_results.loc[0, 'Mean_AUC']:.4f}")
    print(f"  Bootstrap 95% CI: {boot_ci_l:.4f}–{boot_ci_u:.4f}")
    
    print(f"\nCalibration:")
    print(f"  Clinical model:")
    print(f"    Brier Score: {results_clin['brier_score']:.4f}")
    print(f"    Calibration Slope: {results_clin['calibration_slope']:.3f}")
    print(f"  Combined model:")
    print(f"    Brier Score: {results_comb['brier_score']:.4f} "
          f"(Δ = {results_comb['brier_score'] - results_clin['brier_score']:+.4f})")
    print(f"    Calibration Slope: {results_comb['calibration_slope']:.3f} "
          f"(Δ = {results_comb['calibration_slope'] - results_clin['calibration_slope']:+.3f})")
    
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  • vif_results.csv")
    print("  • cv_performance_comparison.csv")
    print("  • bootstrap_auc_scores.csv")
    print("  • model_coefficients.csv")
    print("  • performance_metrics.csv")
    print("  • calibration_summary.csv")
    print("  • calibration_metrics_by_bin_clinical.csv")
    print("  • calibration_metrics_by_bin_combined.csv")
    print("  • roc_curve.png")
    print("  • feature_coefficients.png")
    print("  • confusion_matrix.png")
    print("  • calibration_plot_clinical.png")
    print("  • calibration_plot_combined.png")

if __name__ == "__main__":
    main()
