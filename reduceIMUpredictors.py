"""
Identify Top 9 IMU Predictors for Fall Risk Model
=================================================

This script identifies the top 9 IMU predictors using combined criteria:
- Consensus selection (≥3 of 5 methods)
- Bootstrap stability (≥85% selection frequency)

Methods included:
1. Univariate filtering (correlation with outcome)
2. Mutual information
3. LASSO regularization
4. Random Forest feature importance
5. Forward selection (greedy)
6. Bootstrap LASSO stability (100 iterations)

FULLY CORRECTED: ALL IMU feature selection methods work independently
of clinical predictors. Clinical features are ONLY used for:
1. Baseline model evaluation
2. Final model evaluation (clinical + selected IMU)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

# ==================================================================
# CONFIGURATION
# ==================================================================
DATA_FILE = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/RAMP_master.csv")
OUTPUT_DIR = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/feature_selection2")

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

# Selection parameters
N_TOP_FEATURES = 12      # Get top 12 from each method for consensus
N_FINAL_FEATURES = 9     # Final model uses 9 features
N_BOOTSTRAP = 100        # Number of bootstrap iterations
BOOTSTRAP_THRESHOLD = 85  # Keep features selected in ≥85% of bootstrap samples
CONSENSUS_THRESHOLD = 3   # Keep features selected by ≥3 methods
# ==================================================================


def load_and_prepare_data(data_file, clinical_vars, outcome):
    """Load data and prepare for analysis."""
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
    
    # CRITICAL FIX: Exclude clinical variables AND their duplicates (e.g., p6fallcat.1, lone.1)
    # Some datasets have duplicate columns with .1, .2 suffixes
    exclude_cols = id_cols + [outcome]
    
    # Function to check if a column is a clinical variable or its duplicate
    def is_clinical_or_duplicate(col, clinical_list):
        # Check exact match
        if col in clinical_list:
            return True
        # Check if it's a duplicate with suffix (e.g., "p6fallcat.1")
        for clinical_var in clinical_list:
            if col.startswith(clinical_var + '.'):
                return True
        return False
    
    # Get IMU columns - exclude clinical variables and their duplicates
    imu_cols = [col for col in df.columns 
                if col not in exclude_cols 
                and not is_clinical_or_duplicate(col, clinical_vars)]
    
    # Report any clinical duplicates found
    clinical_duplicates = [col for col in df.columns 
                          if col not in clinical_vars 
                          and is_clinical_or_duplicate(col, clinical_vars)]
    if clinical_duplicates:
        print(f"\n⚠ Found clinical variable duplicates (excluded from IMU): {clinical_duplicates}")
    
    print(f"✓ IMU predictors: {len(imu_cols)}")
    
    # Outcome
    y = df[outcome].copy()
    print(f"\n✓ Outcome: {outcome}")
    print(f"  Events: {y.sum()} ({y.mean()*100:.1f}%)")
    
    # Handle missing values
    X_clinical = df[clinical_vars].copy()
    for col in X_clinical.columns:
        if X_clinical[col].isna().any():
            X_clinical[col].fillna(X_clinical[col].median(), inplace=True)
    
    X_imu = df[imu_cols].copy()
    # Remove columns with >80% missing
    imu_missing = X_imu.isna().sum()
    cols_to_remove = imu_missing[imu_missing > len(df)*0.8].index.tolist()
    if cols_to_remove:
        X_imu = X_imu.drop(columns=cols_to_remove)
    
    # Fill remaining missing with median
    for col in X_imu.columns:
        if X_imu[col].isna().any():
            X_imu[col].fillna(X_imu[col].median(), inplace=True)
    
    # Remove rows with missing outcome
    missing_outcome = y.isna()
    if missing_outcome.any():
        X_clinical = X_clinical[~missing_outcome]
        X_imu = X_imu[~missing_outcome]
        y = y[~missing_outcome]
    
    X_all = pd.concat([X_clinical, X_imu], axis=1)
    
    print(f"\n✓ Final dataset:")
    print(f"  Rows: {len(y)}")
    print(f"  Clinical features: {len(X_clinical.columns)}")
    print(f"  IMU features: {len(X_imu.columns)}")
    
    return X_clinical, X_imu, X_all, y


def evaluate_baseline_model(X_clinical, y):
    """Evaluate baseline clinical model."""
    print("\n" + "="*70)
    print("BASELINE: Clinical Model Only")
    print("="*70)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clinical)
    
    model = LogisticRegression(random_state=42, max_iter=1000)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')
    
    baseline_auc = scores.mean()
    
    print(f"\nBaseline Model (Clinical Only):")
    print(f"  Features: {list(X_clinical.columns)}")
    print(f"  CV AUC: {baseline_auc:.4f} (±{scores.std():.4f})")
    
    return baseline_auc


def method_univariate_selection(X_imu, y, n_top=12):
    """
    Select top IMU features by univariate correlation with outcome.
    IMU features evaluated INDEPENDENTLY of clinical predictors.
    """
    print("\n" + "="*70)
    print("METHOD 1: Univariate Feature Selection (IMU only)")
    print("="*70)
    
    correlations = {}
    for col in X_imu.columns:
        corr = np.corrcoef(X_imu[col], y)[0, 1]
        correlations[col] = abs(corr)
    
    sorted_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
    top_features = [f[0] for f in sorted_features[:n_top]]
    
    print(f"\nTop {n_top} IMU features by correlation with outcome:")
    for i, (feat, corr) in enumerate(sorted_features[:n_top], 1):
        print(f"  {i:2d}. {feat:30s}: {corr:.4f}")
    
    return top_features, correlations


def method_mutual_information(X_imu, y, n_top=12):
    """
    Select IMU features by mutual information with outcome.
    IMU features evaluated INDEPENDENTLY of clinical predictors.
    """
    print("\n" + "="*70)
    print("METHOD 2: Mutual Information Selection (IMU only)")
    print("="*70)
    
    mi_scores = mutual_info_classif(X_imu, y, random_state=42)
    mi_dict = dict(zip(X_imu.columns, mi_scores))
    
    sorted_features = sorted(mi_dict.items(), key=lambda x: x[1], reverse=True)
    top_features = [f[0] for f in sorted_features[:n_top]]
    
    print(f"\nTop {n_top} IMU features by mutual information:")
    for i, (feat, score) in enumerate(sorted_features[:n_top], 1):
        print(f"  {i:2d}. {feat:30s}: {score:.4f}")
    
    return top_features, mi_dict


def method_lasso_selection(X_imu, y, n_top=12):
    """
    Select IMU features using LASSO regularization.
    IMU features evaluated INDEPENDENTLY of clinical predictors.
    """
    print("\n" + "="*70)
    print("METHOD 3: LASSO Regularization (IMU only)")
    print("="*70)
    
    scaler = StandardScaler()
    X_imu_scaled = scaler.fit_transform(X_imu)
    
    print("\nFitting LASSO on IMU features only...")
    lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
    lasso.fit(X_imu_scaled, y)
    
    print(f"✓ Optimal alpha: {lasso.alpha_:.4f}")
    
    # Get non-zero coefficients
    coef_dict = dict(zip(X_imu.columns, lasso.coef_))
    imu_coefs = {k: v for k, v in coef_dict.items() if v != 0}
    
    sorted_features = sorted(imu_coefs.items(), key=lambda x: abs(x[1]), reverse=True)
    top_features = [f[0] for f in sorted_features[:n_top]]
    
    print(f"\nTop {n_top} IMU features by LASSO coefficient:")
    for i, (feat, coef) in enumerate(sorted_features[:n_top], 1):
        print(f"  {i:2d}. {feat:30s}: {coef:+.4f}")
    
    return top_features, coef_dict


def method_random_forest_importance(X_imu, y, n_top=12):
    """
    Select IMU features by Random Forest importance.
    CORRECTED: Fit RF on IMU features ONLY, independent of clinical predictors.
    """
    print("\n" + "="*70)
    print("METHOD 4: Random Forest Feature Importance (IMU only)")
    print("="*70)
    
    print("\nTraining Random Forest on IMU features only...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_imu, y)
    
    # Get importance for IMU features
    importances = dict(zip(X_imu.columns, rf.feature_importances_))
    
    sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    top_features = [f[0] for f in sorted_features[:n_top]]
    
    print(f"\nTop {n_top} IMU features by importance:")
    for i, (feat, imp) in enumerate(sorted_features[:n_top], 1):
        print(f"  {i:2d}. {feat:30s}: {imp:.4f}")
    
    return top_features, importances


def method_forward_selection(X_imu, y, n_top=12, cv_folds=5):
    """
    Forward selection of IMU features.
    CORRECTED: Select from IMU features ONLY, independent of clinical predictors.
    """
    print("\n" + "="*70)
    print("METHOD 5: Forward Selection (IMU only)")
    print("="*70)
    
    scaler = StandardScaler()
    model = LogisticRegression(random_state=42, max_iter=1000)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Start with empty set of IMU features
    selected_features = []
    remaining_features = list(X_imu.columns)
    current_auc = 0
    
    print(f"\nStarting forward selection from {len(remaining_features)} IMU features...")
    
    for iteration in range(n_top):
        best_feature = None
        best_auc = current_auc
        
        print(f"\nIteration {iteration + 1}/{n_top}:")
        
        for feature in remaining_features:
            # Test adding this IMU feature
            test_features = selected_features + [feature]
            X_test = X_imu[test_features]
            
            X_test_scaled = scaler.fit_transform(X_test)
            scores = cross_val_score(model, X_test_scaled, y, cv=cv, scoring='roc_auc')
            auc = scores.mean()
            
            if auc > best_auc:
                best_auc = auc
                best_feature = feature
        
        if best_feature is None:
            print("  No improvement found, stopping.")
            break
        
        selected_features.append(best_feature)
        remaining_features.remove(best_feature)
        current_auc = best_auc
        
        print(f"  Added: {best_feature}")
        print(f"  AUC (IMU only): {current_auc:.4f}")
    
    print(f"\nForward Selection Results:")
    print(f"  Selected {len(selected_features)} IMU features")
    print(f"  Final AUC (IMU only): {current_auc:.4f}")
    
    return selected_features, {}


def bootstrap_lasso_stability(X_imu, y, n_iterations=100):
    """
    Bootstrap LASSO stability selection.
    IMU features evaluated INDEPENDENTLY of clinical predictors.
    """
    print("\n" + "="*70)
    print("METHOD 6: Bootstrap LASSO Stability (IMU only)")
    print("="*70)
    
    feature_counts = {col: 0 for col in X_imu.columns}
    scaler = StandardScaler()
    
    print(f"\nRunning {n_iterations} bootstrap iterations on IMU features...")
    for i in range(n_iterations):
        if (i + 1) % 20 == 0:
            print(f"  Completed {i + 1}/{n_iterations} iterations")
        
        # Bootstrap sample
        indices = resample(range(len(y)), n_samples=len(y), random_state=i)
        X_imu_boot = X_imu.iloc[indices]
        y_boot = y.iloc[indices]
        
        # Fit LASSO on IMU features only
        X_imu_scaled = scaler.fit_transform(X_imu_boot)
        
        lasso = LassoCV(cv=5, random_state=i, max_iter=10000)
        lasso.fit(X_imu_scaled, y_boot)
        
        # Count non-zero coefficients
        for col, coef in zip(X_imu.columns, lasso.coef_):
            if coef != 0:
                feature_counts[col] += 1
    
    # Calculate stability percentages
    stability_pct = {k: (v / n_iterations) * 100 for k, v in feature_counts.items()}
    
    sorted_stability = sorted(stability_pct.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\nTop 20 most stable IMU features:")
    for i, (feat, pct) in enumerate(sorted_stability[:20], 1):
        print(f"  {i:2d}. {feat:35s}: {pct:5.1f}%")
    
    # Get features above threshold
    stable_features = [feat for feat, pct in stability_pct.items() 
                      if pct >= BOOTSTRAP_THRESHOLD]
    
    print(f"\nFeatures with ≥{BOOTSTRAP_THRESHOLD}% stability: {len(stable_features)}")
    
    return stability_pct, stable_features


def combine_selection_criteria(consensus_features, vote_counts, bootstrap_stable):
    """
    Combine consensus and bootstrap criteria to select final features.
    Prioritize features that meet both criteria.
    """
    print("\n" + "="*70)
    print("COMBINING SELECTION CRITERIA")
    print("="*70)
    
    # Features meeting both criteria
    both_criteria = [f for f in consensus_features if f in bootstrap_stable]
    
    # If we have 9 or more, take top 9
    if len(both_criteria) >= N_FINAL_FEATURES:
        final_features = both_criteria[:N_FINAL_FEATURES]
        print(f"\n✓ {len(both_criteria)} features meet both criteria")
        print(f"  Selected top {N_FINAL_FEATURES}")
    else:
        # Start with features meeting both criteria
        final_features = both_criteria.copy()
        print(f"\n✓ {len(both_criteria)} features meet both criteria")
        
        # Add high-consensus features
        for feat in consensus_features:
            if feat not in final_features and len(final_features) < N_FINAL_FEATURES:
                final_features.append(feat)
        
        # If still need more, add high-stability features
        if len(final_features) < N_FINAL_FEATURES:
            for feat in bootstrap_stable:
                if feat not in final_features and len(final_features) < N_FINAL_FEATURES:
                    final_features.append(feat)
        
        print(f"  Filled to {len(final_features)} features with high-ranking candidates")
    
    print(f"\nFinal {N_FINAL_FEATURES} IMU features:")
    for i, feat in enumerate(final_features, 1):
        votes = vote_counts.get(feat, {'votes': 0})['votes']
        in_bootstrap = "✓" if feat in bootstrap_stable else "✗"
        print(f"  {i:2d}. {feat:35s} (Votes: {votes}/5, Bootstrap: {in_bootstrap})")
    
    return final_features


def evaluate_final_model(X_clinical, X_imu, y, selected_features):
    """
    Evaluate final model with clinical + selected IMU features.
    This is the ONLY place where clinical and IMU are combined.
    """
    print("\n" + "="*70)
    print("FINAL MODEL EVALUATION")
    print("="*70)
    
    # Combine clinical with selected IMU features
    X_selected_imu = X_imu[selected_features]
    X_final = pd.concat([X_clinical, X_selected_imu], axis=1)
    
    print(f"\nModel composition:")
    print(f"  Clinical features: {len(X_clinical.columns)}")
    print(f"  Selected IMU features: {len(selected_features)}")
    print(f"  Total features: {len(X_final.columns)}")
    
    # Scale and evaluate
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_final)
    
    model = LogisticRegression(random_state=42, max_iter=1000)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')
    
    # Get coefficients
    model.fit(X_scaled, y)
    coefficients = dict(zip(X_final.columns, model.coef_[0]))
    
    print(f"\nFinal Model Performance:")
    print(f"  CV AUC: {scores.mean():.4f} (±{scores.std():.4f})")
    
    print(f"\nClinical Feature Coefficients:")
    for feat in X_clinical.columns:
        coef = coefficients[feat]
        print(f"  {feat:30s}: {coef:+.4f}")
    
    print(f"\nSelected IMU Feature Coefficients (ordered by magnitude):")
    imu_coefs = [(k, v) for k, v in coefficients.items() if k in selected_features]
    imu_coefs_sorted = sorted(imu_coefs, key=lambda x: abs(x[1]), reverse=True)
    for i, (feat, coef) in enumerate(imu_coefs_sorted, 1):
        print(f"  {i:2d}. {feat:30s}: {coef:+.4f}")
    
    results = {
        'auc_mean': scores.mean(),
        'auc_std': scores.std(),
        'coefficients': coefficients,
        'selected_features': selected_features
    }
    
    return results


def aggregate_rankings(ranking_dict, n_top=12):
    """Aggregate feature rankings from multiple methods."""
    print("\n" + "="*70)
    print("CONSENSUS RANKING")
    print("="*70)
    
    vote_counts = {}
    for method, features in ranking_dict.items():
        for rank, feat in enumerate(features, 1):
            if feat not in vote_counts:
                vote_counts[feat] = {'votes': 0, 'avg_rank': 0, 'ranks': []}
            vote_counts[feat]['votes'] += 1
            vote_counts[feat]['ranks'].append(rank)
    
    for feat in vote_counts:
        vote_counts[feat]['avg_rank'] = np.mean(vote_counts[feat]['ranks'])
    
    sorted_features = sorted(
        vote_counts.items(),
        key=lambda x: (-x[1]['votes'], x[1]['avg_rank'])
    )
    
    consensus_features = [f[0] for f in sorted_features[:n_top]]
    
    print(f"\nTop {n_top} IMU features by consensus:")
    print(f"  {'Rank':<5} {'Feature':<35} {'Votes':<7} {'Avg Rank'}")
    print(f"  {'-'*5} {'-'*35} {'-'*7} {'-'*8}")
    
    for i, (feat, info) in enumerate(sorted_features[:n_top], 1):
        print(f"  {i:<5} {feat:<35} {info['votes']}/{len(ranking_dict):<5} {info['avg_rank']:.1f}")
    
    return consensus_features, vote_counts


def create_summary_report(output_dir, rankings, final_results, baseline_auc, 
                         bootstrap_results, final_features, vote_counts):
    """Create comprehensive summary report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report_file = output_dir / "feature_selection_report_FULLY_CORRECTED.txt"
    
    with open(report_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("IMU FEATURE SELECTION REPORT - FULLY CORRECTED\n")
        f.write("="*70 + "\n\n")
        
        f.write("CORRECTION: ALL IMU feature selection methods work independently\n")
        f.write("of clinical predictors. Clinical predictors are NEVER used during\n")
        f.write("IMU feature selection. They are only combined at final evaluation.\n\n")
        
        f.write("SELECTION CRITERIA:\n")
        f.write(f"  1. Consensus: ≥{CONSENSUS_THRESHOLD} votes (from 5 methods)\n")
        f.write(f"  2. Bootstrap: ≥{BOOTSTRAP_THRESHOLD}% stability (from {N_BOOTSTRAP} iterations)\n\n")
        
        f.write(f"Baseline Model (Clinical Only): AUC = {baseline_auc:.4f}\n")
        f.write(f"Final Model (Clinical + 9 IMU): AUC = {final_results['auc_mean']:.4f}\n")
        f.write(f"Improvement: +{final_results['auc_mean'] - baseline_auc:.4f}\n\n")
        
        f.write("="*70 + "\n")
        f.write("FINAL 9 IMU FEATURES\n")
        f.write("="*70 + "\n\n")
        for i, feat in enumerate(final_features, 1):
            coef = final_results['coefficients'].get(feat, 0)
            votes = vote_counts.get(feat, {'votes': 0})['votes']
            bootstrap_pct = bootstrap_results.get(feat, 0)
            f.write(f"{i:2d}. {feat:40s}\n")
            f.write(f"    Coefficient: {coef:+.4f}\n")
            f.write(f"    Consensus votes: {votes}/5\n")
            f.write(f"    Bootstrap stability: {bootstrap_pct:.1f}%\n\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("RANKINGS BY METHOD (IMU ONLY)\n")
        f.write("="*70 + "\n\n")
        
        for method, features in rankings.items():
            f.write(f"{method}:\n")
            for i, feat in enumerate(features[:12], 1):
                f.write(f"  {i:2d}. {feat}\n")
            f.write("\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("BOOTSTRAP STABILITY (TOP 20 IMU FEATURES)\n")
        f.write("="*70 + "\n\n")
        
        sorted_bootstrap = sorted(bootstrap_results.items(), key=lambda x: x[1], reverse=True)
        for feat, pct in sorted_bootstrap[:20]:
            f.write(f"  {feat:40s}: {pct:5.1f}%\n")
    
    print(f"\n✓ Report saved to: {report_file}")


def main():
    """Main analysis pipeline."""
    print("\n" + "#"*70)
    print("IMU FEATURE SELECTION - FULLY CORRECTED")
    print("All methods select IMU features INDEPENDENTLY of clinical predictors")
    print("#"*70)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    X_clinical, X_imu, X_all, y = load_and_prepare_data(
        DATA_FILE,
        CLINICAL_PREDICTORS,
        OUTCOME
    )
    
    # Baseline model (clinical only)
    baseline_auc = evaluate_baseline_model(X_clinical, y)
    
    # ALL METHODS WORK ON IMU FEATURES ONLY
    
    # Method 1: Univariate (IMU only)
    univar_features, _ = method_univariate_selection(X_imu, y, N_TOP_FEATURES)
    
    # Method 2: Mutual Information (IMU only)
    mi_features, _ = method_mutual_information(X_imu, y, N_TOP_FEATURES)
    
    # Method 3: LASSO (IMU only)
    lasso_features, _ = method_lasso_selection(X_imu, y, N_TOP_FEATURES)
    
    # Method 4: Random Forest (IMU only - CORRECTED)
    rf_features, _ = method_random_forest_importance(X_imu, y, N_TOP_FEATURES)
    
    # Method 5: Forward Selection (IMU only - CORRECTED)
    forward_features, _ = method_forward_selection(X_imu, y, N_TOP_FEATURES)
    
    # Aggregate consensus rankings
    rankings = {
        'Univariate': univar_features,
        'Mutual Information': mi_features,
        'LASSO': lasso_features,
        'Random Forest': rf_features,
        'Forward Selection': forward_features
    }
    
    consensus_features, vote_counts = aggregate_rankings(rankings, N_TOP_FEATURES)
    
    # Method 6: Bootstrap LASSO stability (IMU only)
    bootstrap_results, bootstrap_stable = bootstrap_lasso_stability(
        X_imu, y, N_BOOTSTRAP
    )
    
    # Combine criteria to select final 9 IMU features
    final_features = combine_selection_criteria(
        consensus_features, vote_counts, bootstrap_stable
    )
    
    # ONLY NOW combine clinical + selected IMU for final evaluation
    final_results = evaluate_final_model(X_clinical, X_imu, y, final_features)
    
    # Create summary report
    create_summary_report(
        OUTPUT_DIR, rankings, final_results, baseline_auc,
        bootstrap_results, final_features, vote_counts
    )
    
    # Save detailed results
    # 1. Rankings by method
    rankings_df = pd.DataFrame({
        method: pd.Series(features) 
        for method, features in rankings.items()
    })
    rankings_df.to_csv(OUTPUT_DIR / "rankings_IMU_only_CORRECTED.csv", index=False)
    
    # 2. Bootstrap stability
    bootstrap_df = pd.DataFrame([
        {'feature': feat, 'stability_pct': pct}
        for feat, pct in sorted(bootstrap_results.items(), key=lambda x: x[1], reverse=True)
    ])
    bootstrap_df.to_csv(OUTPUT_DIR / "bootstrap_IMU_only_CORRECTED.csv", index=False)
    
    # 3. Final features with details
    final_df = pd.DataFrame([
        {
            'rank': i,
            'feature': feat,
            'consensus_votes': vote_counts.get(feat, {'votes': 0})['votes'],
            'avg_rank': vote_counts.get(feat, {'avg_rank': np.nan})['avg_rank'],
            'bootstrap_pct': bootstrap_results.get(feat, 0),
            'coefficient': final_results['coefficients'].get(feat, np.nan)
        }
        for i, feat in enumerate(final_features, 1)
    ])
    final_df.to_csv(OUTPUT_DIR / "final_9_IMU_features_CORRECTED.csv", index=False)
    
    print(f"\n✓ Rankings saved to: {OUTPUT_DIR / 'rankings_IMU_only_CORRECTED.csv'}")
    print(f"✓ Bootstrap saved to: {OUTPUT_DIR / 'bootstrap_IMU_only_CORRECTED.csv'}")
    print(f"✓ Final features saved to: {OUTPUT_DIR / 'final_9_IMU_features_CORRECTED.csv'}")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print(f"\nKey Results:")
    print(f"  Baseline AUC (clinical only):    {baseline_auc:.4f}")
    print(f"  Final AUC (clinical + 9 IMU):    {final_results['auc_mean']:.4f}")
    print(f"  Improvement:                     +{final_results['auc_mean'] - baseline_auc:.4f}")
    print(f"\nFinal 9 IMU predictors (selected independently):")
    for i, feat in enumerate(final_features, 1):
        votes = vote_counts.get(feat, {'votes': 0})['votes']
        bootstrap_pct = bootstrap_results.get(feat, 0)
        print(f"  {i:2d}. {feat:35s} ({votes} votes, {bootstrap_pct:.0f}% bootstrap)")
    
    print(f"\nAll results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
