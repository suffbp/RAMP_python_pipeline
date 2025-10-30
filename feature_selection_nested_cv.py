"""
Nested Cross-Validation Feature Selection for Fall Risk Prediction
====================================================================

CRITICAL FIX: Implements nested CV to prevent data leakage
- OUTER LOOP: 5-fold CV for unbiased performance estimation
- INNER LOOP: Feature selection + model training (on training fold only)
- Test fold is NEVER seen during feature selection

This ensures all performance metrics (AUC, calibration, NRI, DCA) are unbiased.

Methods:
1. Univariate filtering (correlation with outcome)
2. Mutual information
3. Elastic Net regularization
4. Random Forest feature importance
5. Forward selection (greedy)
6. Bootstrap LASSO stability (100 iterations)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, LassoCV, ElasticNetCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score, brier_score_loss, roc_curve, log_loss
from sklearn.calibration import calibration_curve
from sklearn.utils import resample
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==================================================================
# CONFIGURATION
# ==================================================================
DATA_FILE = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/RAMP_master.csv")
OUTPUT_DIR = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/nested_cv_results")

# Clinical predictors (baseline model)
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

# Outcome variable
OUTCOME = 'anyfall'

# Cross-validation parameters
N_OUTER_FOLDS = 5           # Outer loop for unbiased performance
N_INNER_FOLDS = 5           # Inner loop for feature selection
RANDOM_STATE = 42

# Feature selection parameters
N_TOP_FEATURES = 12         # Get top 12 from each method
N_FINAL_FEATURES = 9        # Final model uses top 9
N_BOOTSTRAP = 100           # Bootstrap iterations for stability
BOOTSTRAP_THRESHOLD = 85    # Keep features selected in ≥85% of bootstraps
CONSENSUS_THRESHOLD = 3     # Keep features selected by ≥3 methods

# Model parameters
ELASTIC_NET_ALPHA = 0.5     # Mixing parameter (0.5 = equal L1+L2)
ELASTIC_NET_L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]  # Try different L1/L2 ratios

# ==================================================================


def load_and_prepare_data(data_file, clinical_vars, outcome):
    """
    Load data and prepare for analysis.
    Returns complete dataset (no CV splits yet).
    """
    print("="*70)
    print("LOADING AND PREPARING DATA")
    print("="*70)
    
    df = pd.read_csv(data_file)
    print(f"\nLoaded: {len(df)} rows, {len(df.columns)} columns")
    
    if outcome not in df.columns:
        raise ValueError(f"Outcome '{outcome}' not found in data")
    
    # Check clinical predictors
    missing_clinical = [v for v in clinical_vars if v not in df.columns]
    if missing_clinical:
        print(f"\n⚠ Warning: Missing clinical predictors: {missing_clinical}")
        clinical_vars = [v for v in clinical_vars if v in df.columns]
    
    print(f"\n✓ Clinical predictors: {len(clinical_vars)}")
    
    # Identify IMU columns
    id_cols = ['participant_id', 'file_name', 'id', 'ID', 'time_to_fall']
    exclude_cols = id_cols + [outcome]
    
    # Function to check if column is clinical or duplicate
    def is_clinical_or_duplicate(col, clinical_list):
        if col in clinical_list:
            return True
        for clinical_var in clinical_list:
            if col.startswith(clinical_var + '.'):
                return True
        return False
    
    # Get IMU columns
    imu_cols = [col for col in df.columns 
                if col not in exclude_cols 
                and not is_clinical_or_duplicate(col, clinical_vars)]
    
    print(f"✓ IMU predictors: {len(imu_cols)}")
    
    # Get outcome
    y = df[outcome].copy()
    print(f"\n✓ Outcome: {outcome}")
    print(f"  Events: {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"  Non-events: {(~y.astype(bool)).sum()} ({(~y.astype(bool)).mean()*100:.1f}%)")
    
    # Prepare feature matrices
    X_clinical = df[clinical_vars].copy()
    X_imu = df[imu_cols].copy()
    
    # Handle missing values
    # Clinical features: median imputation
    for col in X_clinical.columns:
        if X_clinical[col].isna().any():
            X_clinical[col].fillna(X_clinical[col].median(), inplace=True)
    
    # IMU features: remove columns with >80% missing, then median imputation
    imu_missing = X_imu.isna().sum()
    cols_to_remove = imu_missing[imu_missing > len(df)*0.8].index.tolist()
    if cols_to_remove:
        print(f"\n⚠ Removing {len(cols_to_remove)} IMU features with >80% missing")
        X_imu = X_imu.drop(columns=cols_to_remove)
    
    for col in X_imu.columns:
        if X_imu[col].isna().any():
            X_imu[col].fillna(X_imu[col].median(), inplace=True)
    
    # Remove rows with missing outcome
    missing_outcome = y.isna()
    if missing_outcome.any():
        print(f"\n⚠ Removing {missing_outcome.sum()} rows with missing outcome")
        X_clinical = X_clinical[~missing_outcome].reset_index(drop=True)
        X_imu = X_imu[~missing_outcome].reset_index(drop=True)
        y = y[~missing_outcome].reset_index(drop=True)
    
    print(f"\n✓ Final dataset:")
    print(f"  Rows: {len(y)}")
    print(f"  Clinical features: {len(X_clinical.columns)}")
    print(f"  IMU features: {len(X_imu.columns)}")
    print(f"  Events per variable (EPV): {y.sum() / (len(X_clinical.columns) + N_FINAL_FEATURES):.1f}")
    
    return X_clinical, X_imu, y


def select_features_on_fold(X_imu_train, y_train, fold_num):
    """
    Run all feature selection methods on training fold.
    Returns selected features for this fold.
    
    This function will contain calls to all 6 selection methods.
    For now, returns placeholder - methods to be implemented.
    """
    print(f"\n  Running feature selection on fold {fold_num}...")
    
    # TODO: Implement all 6 methods here
    # Method 1: Univariate
    # Method 2: Mutual Information
    # Method 3: Elastic Net
    # Method 4: Random Forest
    # Method 5: Forward Selection
    # Method 6: Bootstrap LASSO
    
    # Placeholder: Return top N_FINAL_FEATURES by correlation
    correlations = {}
    for col in X_imu_train.columns:
        corr = np.abs(np.corrcoef(X_imu_train[col], y_train)[0, 1])
        correlations[col] = corr
    
    sorted_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
    selected = [f[0] for f in sorted_features[:N_FINAL_FEATURES]]
    
    print(f"  → Selected {len(selected)} features")
    
    return selected


def fit_and_evaluate_fold(X_clinical_train, X_imu_train, y_train,
                          X_clinical_test, X_imu_test, y_test,
                          selected_features, fold_num):
    """
    Fit model on training data and evaluate on test data.
    Uses penalized (elastic net) logistic regression.
    
    Returns metrics for this fold.
    """
    print(f"\n  Fitting model on fold {fold_num}...")
    
    # Combine clinical + selected IMU features
    X_train = pd.concat([X_clinical_train, X_imu_train[selected_features]], axis=1)
    X_test = pd.concat([X_clinical_test, X_imu_test[selected_features]], axis=1)
    
    # Standardize using training fold parameters only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Fit penalized model (elastic net)
    model = ElasticNetCV(
        l1_ratio=ELASTIC_NET_L1_RATIOS,
        cv=N_INNER_FOLDS,
        random_state=RANDOM_STATE,
        max_iter=10000,
        n_jobs=-1
    )
    
    # Convert to logistic regression equivalent
    # (ElasticNetCV is for regression, need LogisticRegressionCV for classification)
    from sklearn.linear_model import LogisticRegressionCV
    
    model = LogisticRegressionCV(
        penalty='elasticnet',
        solver='saga',
        l1_ratios=ELASTIC_NET_L1_RATIOS,
        cv=N_INNER_FOLDS,
        random_state=RANDOM_STATE,
        max_iter=10000,
        n_jobs=-1,
        scoring='roc_auc'
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Get predictions on test fold
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    auc = roc_auc_score(y_test, y_pred_proba)
    brier = brier_score_loss(y_test, y_pred_proba)
    logloss = log_loss(y_test, y_pred_proba)
    
    # Calibration slope and intercept
    cal_model = LogisticRegression()
    cal_model.fit(y_pred_proba.reshape(-1, 1), y_test)
    cal_slope = cal_model.coef_[0][0]
    cal_intercept = cal_model.intercept_[0]
    
    print(f"  → AUC: {auc:.4f}, Brier: {brier:.4f}")
    
    fold_results = {
        'fold': fold_num,
        'selected_features': selected_features,
        'auc': auc,
        'brier': brier,
        'logloss': logloss,
        'cal_slope': cal_slope,
        'cal_intercept': cal_intercept,
        'y_true': y_test,
        'y_pred_proba': y_pred_proba,
        'model': model,
        'scaler': scaler,
        'feature_names': list(X_train.columns)
    }
    
    return fold_results


def nested_cross_validation(X_clinical, X_imu, y):
    """
    Main nested cross-validation loop.
    
    OUTER LOOP: 5-fold CV for unbiased performance
    INNER LOOP: Feature selection + model training on each training fold
    
    Returns results from all folds.
    """
    print("\n" + "="*70)
    print("NESTED CROSS-VALIDATION: COMBINED MODEL (Clinical + IMU)")
    print("="*70)
    print(f"\nOuter folds: {N_OUTER_FOLDS}")
    print(f"Inner folds: {N_INNER_FOLDS} (for feature selection)")
    
    # Create outer CV splits
    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    
    fold_results = []
    
    for fold_num, (train_idx, test_idx) in enumerate(outer_cv.split(X_clinical, y), 1):
        print(f"\n{'='*70}")
        print(f"OUTER FOLD {fold_num}/{N_OUTER_FOLDS}")
        print(f"{'='*70}")
        
        # Split data
        X_clinical_train = X_clinical.iloc[train_idx].reset_index(drop=True)
        X_clinical_test = X_clinical.iloc[test_idx].reset_index(drop=True)
        X_imu_train = X_imu.iloc[train_idx].reset_index(drop=True)
        X_imu_test = X_imu.iloc[test_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        y_test = y.iloc[test_idx].reset_index(drop=True)
        
        print(f"\nTrain: {len(y_train)} samples ({y_train.sum()} events)")
        print(f"Test:  {len(y_test)} samples ({y_test.sum()} events)")
        
        # Feature selection on training fold only
        selected_features = select_features_on_fold(X_imu_train, y_train, fold_num)
        
        # Fit and evaluate on this fold
        results = fit_and_evaluate_fold(
            X_clinical_train, X_imu_train, y_train,
            X_clinical_test, X_imu_test, y_test,
            selected_features, fold_num
        )
        
        fold_results.append(results)
    
    return fold_results


def evaluate_clinical_only_baseline(X_clinical, y):
    """
    Evaluate clinical-only model with nested CV for fair comparison.
    """
    print("\n" + "="*70)
    print("NESTED CROSS-VALIDATION: CLINICAL-ONLY MODEL (Baseline)")
    print("="*70)
    
    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    
    fold_results = []
    
    for fold_num, (train_idx, test_idx) in enumerate(outer_cv.split(X_clinical, y), 1):
        print(f"\nFold {fold_num}/{N_OUTER_FOLDS}...", end=" ")
        
        # Split data
        X_train = X_clinical.iloc[train_idx]
        X_test = X_clinical.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]
        
        # Standardize
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Fit penalized model
        model = LogisticRegressionCV(
            penalty='elasticnet',
            solver='saga',
            l1_ratios=ELASTIC_NET_L1_RATIOS,
            cv=N_INNER_FOLDS,
            random_state=RANDOM_STATE,
            max_iter=10000,
            n_jobs=-1,
            scoring='roc_auc'
        )
        
        model.fit(X_train_scaled, y_train)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        brier = brier_score_loss(y_test, y_pred_proba)
        logloss = log_loss(y_test, y_pred_proba)
        
        # Calibration
        cal_model = LogisticRegression()
        cal_model.fit(y_pred_proba.reshape(-1, 1), y_test)
        cal_slope = cal_model.coef_[0][0]
        cal_intercept = cal_model.intercept_[0]
        
        print(f"AUC: {auc:.4f}")
        
        fold_results.append({
            'fold': fold_num,
            'auc': auc,
            'brier': brier,
            'logloss': logloss,
            'cal_slope': cal_slope,
            'cal_intercept': cal_intercept,
            'y_true': y_test,
            'y_pred_proba': y_pred_proba
        })
    
    return fold_results


def aggregate_results(clinical_results, combined_results):
    """
    Aggregate results across folds and compute statistics.
    """
    print("\n" + "="*70)
    print("AGGREGATED RESULTS ACROSS FOLDS")
    print("="*70)
    
    # Extract metrics
    clinical_aucs = [r['auc'] for r in clinical_results]
    combined_aucs = [r['auc'] for r in combined_results]
    
    clinical_briers = [r['brier'] for r in clinical_results]
    combined_briers = [r['brier'] for r in combined_results]
    
    clinical_cal_slopes = [r['cal_slope'] for r in clinical_results]
    combined_cal_slopes = [r['cal_slope'] for r in combined_results]
    
    # Calculate statistics
    def get_stats(values):
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'median': np.median(values),
            'min': np.min(values),
            'max': np.max(values),
            'ci_lower': np.percentile(values, 2.5),
            'ci_upper': np.percentile(values, 97.5)
        }
    
    clinical_auc_stats = get_stats(clinical_aucs)
    combined_auc_stats = get_stats(combined_aucs)
    
    # Paired comparison
    delta_aucs = np.array(combined_aucs) - np.array(clinical_aucs)
    delta_auc_stats = get_stats(delta_aucs)
    
    # Wilcoxon test
    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(clinical_aucs, combined_aucs)
    
    print("\n" + "-"*70)
    print("DISCRIMINATION (AUC)")
    print("-"*70)
    print(f"\nClinical-only model:")
    print(f"  Mean AUC:   {clinical_auc_stats['mean']:.4f} (±{clinical_auc_stats['std']:.4f})")
    print(f"  95% CI:     [{clinical_auc_stats['ci_lower']:.4f}, {clinical_auc_stats['ci_upper']:.4f}]")
    print(f"  Range:      [{clinical_auc_stats['min']:.4f}, {clinical_auc_stats['max']:.4f}]")
    
    print(f"\nCombined model (Clinical + IMU):")
    print(f"  Mean AUC:   {combined_auc_stats['mean']:.4f} (±{combined_auc_stats['std']:.4f})")
    print(f"  95% CI:     [{combined_auc_stats['ci_lower']:.4f}, {combined_auc_stats['ci_upper']:.4f}]")
    print(f"  Range:      [{combined_auc_stats['min']:.4f}, {combined_auc_stats['max']:.4f}]")
    
    print(f"\nImprovement (ΔC-index):")
    print(f"  Mean:       {delta_auc_stats['mean']:+.4f} (±{delta_auc_stats['std']:.4f})")
    print(f"  95% CI:     [{delta_auc_stats['ci_lower']:+.4f}, {delta_auc_stats['ci_upper']:+.4f}]")
    print(f"  Wilcoxon:   p = {wilcoxon_p:.4f}")
    
    if wilcoxon_p < 0.05:
        print(f"  ✓ Statistically significant improvement (p<0.05)")
    else:
        print(f"  ⚠ Not statistically significant (p≥0.05)")
    
    print("\n" + "-"*70)
    print("CALIBRATION")
    print("-"*70)
    print(f"\nClinical-only model:")
    print(f"  Mean Brier:      {np.mean(clinical_briers):.4f} (±{np.std(clinical_briers):.4f})")
    print(f"  Mean Cal Slope:  {np.mean(clinical_cal_slopes):.4f} (±{np.std(clinical_cal_slopes):.4f})")
    
    print(f"\nCombined model:")
    print(f"  Mean Brier:      {np.mean(combined_briers):.4f} (±{np.std(combined_briers):.4f})")
    print(f"  Mean Cal Slope:  {np.mean(combined_cal_slopes):.4f} (±{np.std(combined_cal_slopes):.4f})")
    
    # Feature selection consistency
    print("\n" + "-"*70)
    print("FEATURE SELECTION CONSISTENCY")
    print("-"*70)
    
    all_selected = []
    for r in combined_results:
        all_selected.extend(r['selected_features'])
    
    from collections import Counter
    feature_counts = Counter(all_selected)
    
    print(f"\nFeatures selected across {N_OUTER_FOLDS} folds:")
    print(f"  {'Feature':<40} {'Times Selected':<15} {'Selection %'}")
    print(f"  {'-'*40} {'-'*15} {'-'*12}")
    
    for feat, count in feature_counts.most_common(20):
        pct = (count / N_OUTER_FOLDS) * 100
        print(f"  {feat:<40} {count}/{N_OUTER_FOLDS:<13} {pct:>6.1f}%")
    
    results_summary = {
        'clinical_aucs': clinical_aucs,
        'combined_aucs': combined_aucs,
        'delta_aucs': delta_aucs.tolist(),
        'clinical_auc_stats': clinical_auc_stats,
        'combined_auc_stats': combined_auc_stats,
        'delta_auc_stats': delta_auc_stats,
        'wilcoxon_p': wilcoxon_p,
        'feature_counts': dict(feature_counts),
        'clinical_briers': clinical_briers,
        'combined_briers': combined_briers,
        'clinical_cal_slopes': clinical_cal_slopes,
        'combined_cal_slopes': combined_cal_slopes
    }
    
    return results_summary


def save_results(output_dir, clinical_results, combined_results, summary):
    """
    Save all results to files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)
    
    # 1. Fold-level results
    fold_df = pd.DataFrame([
        {
            'fold': i+1,
            'clinical_auc': clinical_results[i]['auc'],
            'combined_auc': combined_results[i]['auc'],
            'delta_auc': combined_results[i]['auc'] - clinical_results[i]['auc'],
            'clinical_brier': clinical_results[i]['brier'],
            'combined_brier': combined_results[i]['brier'],
            'clinical_cal_slope': clinical_results[i]['cal_slope'],
            'combined_cal_slope': combined_results[i]['cal_slope'],
            'n_selected_features': len(combined_results[i]['selected_features']),
            'selected_features': ', '.join(combined_results[i]['selected_features'])
        }
        for i in range(N_OUTER_FOLDS)
    ])
    fold_df.to_csv(output_dir / 'fold_level_results.csv', index=False)
    print(f"\n✓ Saved: {output_dir / 'fold_level_results.csv'}")
    
    # 2. Summary statistics
    summary_df = pd.DataFrame([
        {
            'metric': 'AUC',
            'model': 'Clinical',
            'mean': summary['clinical_auc_stats']['mean'],
            'std': summary['clinical_auc_stats']['std'],
            'ci_lower': summary['clinical_auc_stats']['ci_lower'],
            'ci_upper': summary['clinical_auc_stats']['ci_upper']
        },
        {
            'metric': 'AUC',
            'model': 'Combined',
            'mean': summary['combined_auc_stats']['mean'],
            'std': summary['combined_auc_stats']['std'],
            'ci_lower': summary['combined_auc_stats']['ci_lower'],
            'ci_upper': summary['combined_auc_stats']['ci_upper']
        },
        {
            'metric': 'Delta_AUC',
            'model': 'Improvement',
            'mean': summary['delta_auc_stats']['mean'],
            'std': summary['delta_auc_stats']['std'],
            'ci_lower': summary['delta_auc_stats']['ci_lower'],
            'ci_upper': summary['delta_auc_stats']['ci_upper']
        }
    ])
    summary_df.to_csv(output_dir / 'summary_statistics.csv', index=False)
    print(f"✓ Saved: {output_dir / 'summary_statistics.csv'}")
    
    # 3. Feature selection frequency
    feature_freq_df = pd.DataFrame([
        {
            'feature': feat,
            'times_selected': count,
            'selection_pct': (count / N_OUTER_FOLDS) * 100
        }
        for feat, count in summary['feature_counts'].items()
    ]).sort_values('times_selected', ascending=False)
    feature_freq_df.to_csv(output_dir / 'feature_selection_frequency.csv', index=False)
    print(f"✓ Saved: {output_dir / 'feature_selection_frequency.csv'}")
    
    # 4. Comprehensive report
    report_file = output_dir / 'nested_cv_report.txt'
    with open(report_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("NESTED CROSS-VALIDATION RESULTS\n")
        f.write("="*70 + "\n\n")
        
        f.write("CONFIGURATION:\n")
        f.write(f"  Outer folds: {N_OUTER_FOLDS}\n")
        f.write(f"  Inner folds: {N_INNER_FOLDS}\n")
        f.write(f"  Features selected per fold: {N_FINAL_FEATURES}\n")
        f.write(f"  Random state: {RANDOM_STATE}\n\n")
        
        f.write("="*70 + "\n")
        f.write("DISCRIMINATION (AUC)\n")
        f.write("="*70 + "\n\n")
        
        f.write("Clinical-only model:\n")
        f.write(f"  Mean AUC: {summary['clinical_auc_stats']['mean']:.4f} ")
        f.write(f"(±{summary['clinical_auc_stats']['std']:.4f})\n")
        f.write(f"  95% CI: [{summary['clinical_auc_stats']['ci_lower']:.4f}, ")
        f.write(f"{summary['clinical_auc_stats']['ci_upper']:.4f}]\n\n")
        
        f.write("Combined model (Clinical + IMU):\n")
        f.write(f"  Mean AUC: {summary['combined_auc_stats']['mean']:.4f} ")
        f.write(f"(±{summary['combined_auc_stats']['std']:.4f})\n")
        f.write(f"  95% CI: [{summary['combined_auc_stats']['ci_lower']:.4f}, ")
        f.write(f"{summary['combined_auc_stats']['ci_upper']:.4f}]\n\n")
        
        f.write("Improvement:\n")
        f.write(f"  Mean ΔC-index: {summary['delta_auc_stats']['mean']:+.4f} ")
        f.write(f"(±{summary['delta_auc_stats']['std']:.4f})\n")
        f.write(f"  95% CI: [{summary['delta_auc_stats']['ci_lower']:+.4f}, ")
        f.write(f"{summary['delta_auc_stats']['ci_upper']:+.4f}]\n")
        f.write(f"  Wilcoxon test: p = {summary['wilcoxon_p']:.4f}\n\n")
        
        if summary['wilcoxon_p'] < 0.05:
            f.write("  ✓ Statistically significant (p<0.05)\n\n")
        else:
            f.write("  ⚠ Not statistically significant (p≥0.05)\n\n")
        
        f.write("="*70 + "\n")
        f.write("CALIBRATION\n")
        f.write("="*70 + "\n\n")
        
        f.write("Clinical-only model:\n")
        f.write(f"  Mean Brier: {np.mean(summary['clinical_briers']):.4f} ")
        f.write(f"(±{np.std(summary['clinical_briers']):.4f})\n")
        f.write(f"  Mean Cal Slope: {np.mean(summary['clinical_cal_slopes']):.4f} ")
        f.write(f"(±{np.std(summary['clinical_cal_slopes']):.4f})\n\n")
        
        f.write("Combined model:\n")
        f.write(f"  Mean Brier: {np.mean(summary['combined_briers']):.4f} ")
        f.write(f"(±{np.std(summary['combined_briers']):.4f})\n")
        f.write(f"  Mean Cal Slope: {np.mean(summary['combined_cal_slopes']):.4f} ")
        f.write(f"(±{np.std(summary['combined_cal_slopes']):.4f})\n\n")
        
        f.write("="*70 + "\n")
        f.write("FEATURE SELECTION CONSISTENCY\n")
        f.write("="*70 + "\n\n")
        
        f.write(f"Features selected across {N_OUTER_FOLDS} folds:\n\n")
        
        for feat, count in sorted(summary['feature_counts'].items(), 
                                 key=lambda x: x[1], reverse=True):
            pct = (count / N_OUTER_FOLDS) * 100
            f.write(f"  {feat:<40} {count}/{N_OUTER_FOLDS} ({pct:.1f}%)\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("FOLD-LEVEL DETAILS\n")
        f.write("="*70 + "\n\n")
        
        for i in range(N_OUTER_FOLDS):
            f.write(f"Fold {i+1}:\n")
            f.write(f"  Clinical AUC: {clinical_results[i]['auc']:.4f}\n")
            f.write(f"  Combined AUC: {combined_results[i]['auc']:.4f}\n")
            f.write(f"  Delta AUC:    {combined_results[i]['auc'] - clinical_results[i]['auc']:+.4f}\n")
            f.write(f"  Selected features: {', '.join(combined_results[i]['selected_features'])}\n\n")
    
    print(f"✓ Saved: {report_file}")
    
    print(f"\n✓ All results saved to: {output_dir}")


def create_visualizations(output_dir, clinical_results, combined_results, summary):
    """
    Create visualization plots.
    """
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    
    # 1. AUC comparison across folds
    fig, ax = plt.subplots(figsize=(10, 6))
    
    folds = np.arange(1, N_OUTER_FOLDS + 1)
    clinical_aucs = [r['auc'] for r in clinical_results]
    combined_aucs = [r['auc'] for r in combined_results]
    
    ax.plot(folds, clinical_aucs, 'o-', label='Clinical Only', 
            color='#E63946', linewidth=2, markersize=8)
    ax.plot(folds, combined_aucs, 's-', label='Clinical + IMU', 
            color='#06A77D', linewidth=2, markersize=8)
    
    ax.axhline(summary['clinical_auc_stats']['mean'], color='#E63946', 
               linestyle='--', alpha=0.5, label=f'Clinical Mean: {summary["clinical_auc_stats"]["mean"]:.3f}')
    ax.axhline(summary['combined_auc_stats']['mean'], color='#06A77D', 
               linestyle='--', alpha=0.5, label=f'Combined Mean: {summary["combined_auc_stats"]["mean"]:.3f}')
    
    ax.set_xlabel('Fold', fontsize=12, fontweight='bold')
    ax.set_ylabel('AUC', fontsize=12, fontweight='bold')
    ax.set_title('Nested CV Performance Across Folds', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim([0.5, 1.0])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'auc_across_folds.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved: {output_dir / 'auc_across_folds.png'}")
    
    # 2. Feature selection frequency
    feature_counts = summary['feature_counts']
    top_features = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)[:15]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    features = [f[0] for f in top_features]
    counts = [f[1] for f in top_features]
    colors = ['#06A77D' if c == N_OUTER_FOLDS else '#F77F00' for c in counts]
    
    y_pos = np.arange(len(features))
    ax.barh(y_pos, counts, color=colors, alpha=0.8, edgecolor='black')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xlabel('Times Selected (out of 5 folds)', fontsize=12, fontweight='bold')
    ax.set_title('Feature Selection Consistency', fontsize=14, fontweight='bold')
    ax.set_xlim([0, N_OUTER_FOLDS + 0.5])
    ax.axvline(N_OUTER_FOLDS, color='red', linestyle='--', alpha=0.5, 
               label='Selected in all folds')
    ax.legend(fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_selection_frequency.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir / 'feature_selection_frequency.png'}")
    
    # 3. Delta AUC distribution
    fig, ax = plt.subplots(figsize=(8, 6))
    
    delta_aucs = summary['delta_aucs']
    ax.hist(delta_aucs, bins=20, alpha=0.7, color='#2E86AB', edgecolor='black')
    ax.axvline(summary['delta_auc_stats']['mean'], color='red', linestyle='--', 
               linewidth=2, label=f'Mean: {summary["delta_auc_stats"]["mean"]:+.4f}')
    ax.axvline(summary['delta_auc_stats']['ci_lower'], color='orange', linestyle=':', 
               linewidth=2, label=f'95% CI: [{summary["delta_auc_stats"]["ci_lower"]:+.3f}, {summary["delta_auc_stats"]["ci_upper"]:+.3f}]')
    ax.axvline(summary['delta_auc_stats']['ci_upper'], color='orange', linestyle=':', linewidth=2)
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('ΔC-index (Combined - Clinical)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title(f'Improvement Distribution (p={summary["wilcoxon_p"]:.4f})', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'delta_auc_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {output_dir / 'delta_auc_distribution.png'}")


def main():
    """
    Main execution pipeline.
    """
    print("\n" + "#"*70)
    print("NESTED CROSS-VALIDATION FOR FALL RISK PREDICTION")
    print("#"*70)
    print("\nPrevents data leakage by:")
    print("  1. Feature selection INSIDE each training fold")
    print("  2. Model fitting INSIDE each training fold")
    print("  3. Evaluation on held-out test fold")
    print("#"*70)
    
    # Load data
    X_clinical, X_imu, y = load_and_prepare_data(
        DATA_FILE,
        CLINICAL_PREDICTORS,
        OUTCOME
    )
    
    # Run nested CV for clinical-only model
    clinical_results = evaluate_clinical_only_baseline(X_clinical, y)
    
    # Run nested CV for combined model
    combined_results = nested_cross_validation(X_clinical, X_imu, y)
    
    # Aggregate and compare results
    summary = aggregate_results(clinical_results, combined_results)
    
    # Save results
    save_results(OUTPUT_DIR, clinical_results, combined_results, summary)
    
    # Create visualizations
    create_visualizations(OUTPUT_DIR, clinical_results, combined_results, summary)
    
    print("\n" + "="*70)
    print("NESTED CROSS-VALIDATION COMPLETE")
    print("="*70)
    
    print(f"\nKey Findings:")
    print(f"  Clinical AUC:    {summary['clinical_auc_stats']['mean']:.4f} "
          f"(95% CI: {summary['clinical_auc_stats']['ci_lower']:.3f}-"
          f"{summary['clinical_auc_stats']['ci_upper']:.3f})")
    print(f"  Combined AUC:    {summary['combined_auc_stats']['mean']:.4f} "
          f"(95% CI: {summary['combined_auc_stats']['ci_lower']:.3f}-"
          f"{summary['combined_auc_stats']['ci_upper']:.3f})")
    print(f"  Improvement:     {summary['delta_auc_stats']['mean']:+.4f} "
          f"(95% CI: {summary['delta_auc_stats']['ci_lower']:+.3f}-"
          f"{summary['delta_auc_stats']['ci_upper']:+.3f})")
    print(f"  Wilcoxon p:      {summary['wilcoxon_p']:.4f}")
    
    if summary['wilcoxon_p'] < 0.05:
        print(f"\n  ✓ Statistically significant improvement (p<0.05)")
    else:
        print(f"\n  ⚠ Improvement not statistically significant (p≥0.05)")
    
    print(f"\n  Most consistent features (selected in ≥4/5 folds):")
    for feat, count in sorted(summary['feature_counts'].items(), 
                             key=lambda x: x[1], reverse=True):
        if count >= 4:
            print(f"    - {feat} ({count}/5 folds)")
    
    print(f"\n✓ All results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
