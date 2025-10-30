"""
Survival Analysis: Time to First Fall (180 days)
================================================

COMPREHENSIVE ANALYSIS INCLUDING:
- Cox proportional hazards models (Clinical vs Combined)
- Proportional hazards assumption testing (Schoenfeld residuals)
- Bootstrap validation with out-of-bag testing
- THRESHOLD OPTIMIZATION:
  * Time-dependent ROC analysis
  * Log-rank test optimization
  * Decision curve analysis
  * Multiple risk group optimization
- Comparison with logistic regression optimal threshold (0.30)

Author: Research Assistant
Date: 2025
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test, multivariate_logrank_test
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# Plotting style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('ggplot')

# ==================================================================
# CONFIGURATION
# ==================================================================
DATA_FILE = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/RAMP_master.csv")
OUTPUT_DIR = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/survival_analysis")

CLINICAL_PREDICTORS = [
    'agecat', 'risk_depression_any', 'risk_anemia_any', 
    'frid_opioids_any', 'frid_oral_hypoglycaemics_any', 
    'frid_antihistamines_any', 'lone', 'isol', 'p6fallcat'
]

IMU_FEATURES = [
    'si_domfrqgy',
    'si_bnd051gy',
    'st_bnd005ac',
    'st_dur_s'
]

TIME_COL = 'time_to_fall'
EVENT_COL = 'anyfall'
MAX_TIME = 180  # Censor at 180 days

# Reference threshold from logistic regression analysis
LOGISTIC_THRESHOLD = 0.30  # Optimal for binary anyfall prediction

# Time points for time-dependent analysis
TIME_POINTS = [30, 60, 90, 180]

# Candidate thresholds for optimization
CANDIDATE_THRESHOLDS = np.arange(0.10, 0.91, 0.05)

N_BOOTSTRAP = 1000
RANDOM_STATE = 42

# ==================================================================


def load_and_prepare_survival_data():
    """
    Load and prepare data for survival analysis.
    """
    print("="*70)
    print("SURVIVAL ANALYSIS: Preparing Data")
    print("="*70)
    
    df = pd.read_csv(DATA_FILE)
    
    # Check if time_to_fall exists
    if TIME_COL not in df.columns:
        print(f"\n⚠ Warning: '{TIME_COL}' not found in data")
        print("  Available time-related columns:")
        time_cols = [col for col in df.columns if 'time' in col.lower() or 'days' in col.lower()]
        for col in time_cols:
            print(f"    - {col}")
        
        if 'days_to_fall' in df.columns:
            print(f"\n  Using 'days_to_fall' as time variable")
            df[TIME_COL] = df['days_to_fall']
        else:
            print(f"\n  ERROR: No suitable time variable found")
            return None, None, None, None
    
    # Prepare predictors
    X_clinical = df[CLINICAL_PREDICTORS].copy()
    X_imu = df[IMU_FEATURES].copy()
    
    # Handle missing in predictors
    X_all = pd.concat([X_clinical, X_imu], axis=1)
    for col in X_all.columns:
        if X_all[col].isna().any():
            X_all[col].fillna(X_all[col].median(), inplace=True)
    
    # Prepare outcome
    if EVENT_COL not in df.columns:
        print(f"\n⚠ Warning: '{EVENT_COL}' not found, creating from time variable")
        df[EVENT_COL] = (df[TIME_COL] <= MAX_TIME).astype(int)
    
    # Get time and event
    time = df[TIME_COL].copy()
    event = df[EVENT_COL].copy()
    
    # For non-fallers, set time to MAX_TIME if missing
    mask_no_fall = (event == 0) | event.isna()
    time.loc[mask_no_fall & time.isna()] = MAX_TIME
    
    # If event is missing but time exists, assume no fall
    event.loc[event.isna() & time.notna()] = 0
    
    # Censor at MAX_TIME days
    time = time.clip(upper=MAX_TIME)
    
    # Only remove if BOTH time and event are missing
    mask = ~(time.isna() & event.isna())
    X_clinical = X_all[CLINICAL_PREDICTORS][mask].reset_index(drop=True)
    X_imu = X_all[IMU_FEATURES][mask].reset_index(drop=True)
    time = time[mask].reset_index(drop=True)
    event = event[mask].reset_index(drop=True)
    
    # Fill any remaining missing
    time.fillna(MAX_TIME, inplace=True)
    event.fillna(0, inplace=True)
    
    print(f"\n✓ Data prepared:")
    print(f"  Total: {len(time)} participants")
    print(f"  Events: {event.sum()} falls ({event.mean()*100:.1f}%)")
    print(f"  Censored: {(~event.astype(bool)).sum()} ({(~event.astype(bool)).mean()*100:.1f}%)")
    print(f"  Median follow-up: {time.median():.1f} days")
    print(f"  Follow-up range: {time.min():.0f}-{time.max():.0f} days")
    
    if event.sum() == len(event):
        print(f"\n  ⚠️ NOTE: No censored observations")
        print(f"     Cox regression results will be similar to logistic regression")
    
    return X_clinical, X_imu, time, event


def fit_cox_models(X_clinical, X_imu, time, event):
    """
    Fit Cox proportional hazards models.
    """
    print("\n" + "="*70)
    print("Fitting Cox Proportional Hazards Models")
    print("="*70)
    
    # Prepare data for lifelines
    df_clinical = X_clinical.copy()
    df_clinical['time'] = time
    df_clinical['event'] = event
    
    df_combined = pd.concat([X_clinical, X_imu], axis=1)
    df_combined['time'] = time
    df_combined['event'] = event
    
    # Fit clinical model
    print("\n1. Clinical-only model:")
    cph_clinical = CoxPHFitter()
    cph_clinical.fit(df_clinical, duration_col='time', event_col='event')
    
    print(f"   Concordance: {cph_clinical.concordance_index_:.4f}")
    print(f"   Log-likelihood: {cph_clinical.log_likelihood_:.2f}")
    print(f"   AIC (partial): {cph_clinical.AIC_partial_:.2f}")
    
    # Fit combined model
    print("\n2. Combined model (Clinical + IMU):")
    cph_combined = CoxPHFitter()
    cph_combined.fit(df_combined, duration_col='time', event_col='event')
    
    print(f"   Concordance: {cph_combined.concordance_index_:.4f}")
    print(f"   Log-likelihood: {cph_combined.log_likelihood_:.2f}")
    print(f"   AIC (partial): {cph_combined.AIC_partial_:.2f}")
    
    # Compare models
    print("\n" + "-"*70)
    print("Model Comparison:")
    print("-"*70)
    
    c_diff = cph_combined.concordance_index_ - cph_clinical.concordance_index_
    print(f"  ΔC-index: {c_diff:+.4f}")
    
    ll_diff = cph_combined.log_likelihood_ - cph_clinical.log_likelihood_
    print(f"  ΔLog-likelihood: {ll_diff:+.2f}")
    
    # Likelihood ratio test
    lr_statistic = 2 * ll_diff
    df_diff = len(IMU_FEATURES)
    lr_pvalue = 1 - stats.chi2.cdf(lr_statistic, df_diff)
    
    print(f"\n  Likelihood Ratio Test:")
    print(f"    χ² = {lr_statistic:.2f} (df={df_diff})")
    print(f"    p-value = {lr_pvalue:.4f}")
    print(f"    {'✓ Combined model significantly better (p<0.05)' if lr_pvalue < 0.05 else '⚠ Combined model NOT significantly better (p≥0.05)'}")
    
    # AIC comparison
    aic_diff = cph_clinical.AIC_partial_ - cph_combined.AIC_partial_
    print(f"\n  AIC (partial) Comparison:")
    print(f"    ΔAIC: {aic_diff:+.2f}")
    if aic_diff > 2:
        print(f"    ✓ Combined model preferred (ΔAIC > 2)")
    elif aic_diff < -2:
        print(f"    ⚠ Clinical model preferred (ΔAIC < -2)")
    else:
        print(f"    ⚠ Models comparable (|ΔAIC| ≤ 2)")
    
    results = {
        'clinical_model': cph_clinical,
        'combined_model': cph_combined,
        'df_clinical': df_clinical,
        'df_combined': df_combined,
        'c_index_clinical': cph_clinical.concordance_index_,
        'c_index_combined': cph_combined.concordance_index_,
        'c_index_diff': c_diff,
        'lr_statistic': lr_statistic,
        'lr_pvalue': lr_pvalue,
        'aic_diff': aic_diff
    }
    
    return results


def test_proportional_hazards_assumption(cph_model, df, model_name, output_dir):
    """
    Test proportional hazards assumption using Schoenfeld residuals.
    """
    print("\n" + "="*70)
    print(f"Cox PH Assumptions Testing: {model_name}")
    print("="*70)
    
    print("\n1. Schoenfeld Residual Test:")
    print("-"*70)
    
    try:
        # Use lifelines built-in check
        ph_test_result = cph_model.check_assumptions(df, p_value_threshold=0.05, show_plots=False)
        print("Proportional hazard assumption test completed.")
    except Exception as e:
        print(f"⚠ Could not complete automated PH test: {e}")
    
    print("\nInterpretation:")
    print("  p > 0.05: Proportional hazards assumption satisfied")
    print("  p ≤ 0.05: Proportional hazards assumption VIOLATED")
    
    # Create Schoenfeld residual plots
    print("\n2. Creating Schoenfeld Residual Plots...")
    create_schoenfeld_plots(cph_model, df, model_name, output_dir)
    
    print("\n3. Summary:")
    print("-"*70)
    print("  Review Schoenfeld residual plots for visual assessment")
    print("  Flat smoothed lines → PH assumption met")
    print("  Systematic trends → Time-varying effects present")
    
    return []


def create_schoenfeld_plots(cph_model, df, model_name, output_dir):
    """
    Create Schoenfeld residual plots for visual inspection.
    """
    try:
        residuals = cph_model.compute_residuals(df, 'schoenfeld')
        
        features = [col for col in df.columns if col not in ['time', 'event']]
        
        n_features = len(features)
        n_cols = 3
        n_rows = int(np.ceil(n_features / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        for idx, feature in enumerate(features):
            ax = axes[idx]
            
            if feature in residuals.columns:
                resid = residuals[feature]
                time_points = residuals.index
                
                ax.scatter(time_points, resid, alpha=0.5, s=20, color='#2E86AB')
                
                # Smoothed line
                from scipy.signal import savgol_filter
                if len(resid) > 10:
                    try:
                        sort_idx = np.argsort(time_points)
                        time_sorted = time_points[sort_idx]
                        resid_sorted = resid.values[sort_idx]
                        
                        window = min(51, len(resid_sorted) if len(resid_sorted) % 2 == 1 else len(resid_sorted) - 1)
                        if window >= 5:
                            smooth = savgol_filter(resid_sorted, window_length=window, polyorder=3)
                            ax.plot(time_sorted, smooth, color='red', linewidth=2, label='Smoothed trend')
                    except:
                        pass
                
                ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
                ax.set_xlabel('Time (days)', fontsize=10)
                ax.set_ylabel('Scaled Schoenfeld Residual', fontsize=10)
                ax.set_title(f'{feature}', fontsize=11, fontweight='bold')
                ax.grid(alpha=0.3)
                
                if idx == 0:
                    ax.legend(loc='best', fontsize=8)
        
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        fig.suptitle(f'Schoenfeld Residuals: {model_name}\n(Flat trend = PH assumption satisfied)', 
                     fontsize=14, fontweight='bold', y=1.00)
        
        plt.tight_layout()
        filename = f"schoenfeld_residuals_{model_name.lower().replace(' ', '_')}.png"
        plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: {filename}")
        
    except Exception as e:
        print(f"  ⚠ Could not create Schoenfeld plots: {e}")


def plot_hazard_ratios(cph_model, output_dir, model_name):
    """
    Plot hazard ratios with 95% CIs.
    """
    summary = cph_model.summary.sort_values('p', ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, max(6, len(summary) * 0.35)))
    
    coefs = summary['exp(coef)'].values
    ci_lower = summary['exp(coef) lower 95%'].values
    ci_upper = summary['exp(coef) upper 95%'].values
    features = summary.index.values
    p_values = summary['p'].values
    
    colors = []
    for hr, p in zip(coefs, p_values):
        if p < 0.05:
            colors.append('#E63946' if hr < 1 else '#06A77D')
        else:
            colors.append('#999999')
    
    y_pos = np.arange(len(features))
    
    ax.errorbar(coefs, y_pos, 
                xerr=[coefs - ci_lower, ci_upper - coefs],
                fmt='o', markersize=8, capsize=5, capthick=2,
                color='none', ecolor='gray', elinewidth=2)
    
    ax.scatter(coefs, y_pos, c=colors, s=100, alpha=0.8, zorder=3, 
              edgecolors='black', linewidth=1.5)
    
    ax.axvline(x=1, color='black', linestyle='--', linewidth=2, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, fontsize=10)
    ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=14, fontweight='bold')
    ax.set_title(f'Hazard Ratios: {model_name}', fontsize=16, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    for i, (hr, p) in enumerate(zip(coefs, p_values)):
        if p < 0.001:
            ax.text(hr, i, ' ***', fontsize=12, va='center', ha='left')
        elif p < 0.01:
            ax.text(hr, i, ' **', fontsize=12, va='center', ha='left')
        elif p < 0.05:
            ax.text(hr, i, ' *', fontsize=12, va='center', ha='left')
    
    from matplotlib.patches import Patch
    legend_elements = [
        plt.Line2D([0], [0], color='black', linestyle='--', linewidth=2, label='HR=1 (no effect)'),
        Patch(facecolor='#06A77D', edgecolor='black', label='HR>1 (p<0.05)'),
        Patch(facecolor='#E63946', edgecolor='black', label='HR<1 (p<0.05)'),
        Patch(facecolor='#999999', edgecolor='black', label='Not significant')
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc='best')
    
    if coefs.max() / coefs.min() > 10:
        ax.set_xscale('log')
    
    plt.tight_layout()
    filename = f"hazard_ratios_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {filename}")


# ==================================================================
# THRESHOLD OPTIMIZATION METHODS
# ==================================================================

def time_dependent_roc_analysis(X_clinical, X_imu, time, event, cph_model, 
                                time_points, output_dir, model_name):
    """
    Perform time-dependent ROC analysis to find optimal thresholds at specific time points.
    """
    print(f"\n{'='*70}")
    print(f"Time-Dependent ROC Analysis: {model_name}")
    print(f"{'='*70}")
    
    if 'combined' in model_name.lower():
        X = pd.concat([X_clinical, X_imu], axis=1)
    else:
        X = X_clinical
    
    risk_scores = cph_model.predict_partial_hazard(X)
    risk_percentiles = stats.rankdata(risk_scores, method='average') / len(risk_scores)
    
    optimal_thresholds = []
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, t in enumerate(time_points):
        print(f"\nTime point: {t} days")
        print("-" * 50)
        
        y_t = ((time <= t) & (event == 1)).astype(int)
        
        if y_t.sum() < 5:
            print(f"  ⚠ Too few events ({y_t.sum()}) at {t} days - skipping")
            continue
        
        fpr, tpr, thresholds_roc = roc_curve(y_t, risk_percentiles)
        roc_auc = auc(fpr, tpr)
        
        youden_index = tpr - fpr
        optimal_idx = np.argmax(youden_index)
        optimal_threshold = thresholds_roc[optimal_idx]
        optimal_sens = tpr[optimal_idx]
        optimal_spec = 1 - fpr[optimal_idx]
        
        print(f"  AUC: {roc_auc:.4f}")
        print(f"  Optimal threshold: {optimal_threshold:.3f} ({optimal_threshold*100:.1f}%ile)")
        print(f"  Sensitivity: {optimal_sens:.3f}")
        print(f"  Specificity: {optimal_spec:.3f}")
        print(f"  Youden's Index: {youden_index[optimal_idx]:.3f}")
        
        optimal_thresholds.append({
            'time_point': t,
            'threshold': optimal_threshold,
            'sensitivity': optimal_sens,
            'specificity': optimal_spec,
            'youden_index': youden_index[optimal_idx],
            'auc': roc_auc
        })
        
        ax = axes[idx]
        ax.plot(fpr, tpr, color='#2E86AB', linewidth=2, 
               label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
        ax.scatter(fpr[optimal_idx], tpr[optimal_idx], color='red', s=100, 
                  zorder=5, label=f'Optimal = {optimal_threshold:.2f}')
        ax.set_xlabel('False Positive Rate', fontsize=11)
        ax.set_ylabel('True Positive Rate', fontsize=11)
        ax.set_title(f'{t}-Day ROC Curve', fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(alpha=0.3)
    
    plt.suptitle(f'Time-Dependent ROC Analysis: {model_name}', 
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    filename = f"time_dependent_roc_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {filename}")
    
    opt_df = pd.DataFrame(optimal_thresholds)
    
    print(f"\n{'='*70}")
    print("Summary: Optimal Thresholds by Time Point")
    print(f"{'='*70}")
    print(opt_df.to_string(index=False))
    
    threshold_range = opt_df['threshold'].max() - opt_df['threshold'].min()
    print(f"\nThreshold range: {threshold_range:.3f}")
    if threshold_range < 0.10:
        print("✓ Thresholds are consistent across time points")
        recommended = opt_df['threshold'].mean()
        print(f"  Recommended threshold: {recommended:.3f} ({recommended*100:.1f}%ile)")
    else:
        print("⚠ Thresholds vary substantially across time points")
        print("  Consider time-varying thresholds")
    
    return opt_df


def optimize_threshold_logrank(X_clinical, X_imu, time, event, cph_model, 
                              candidate_thresholds, output_dir, model_name):
    """
    Test multiple thresholds to find which maximizes log-rank test statistic.
    """
    print(f"\n{'='*70}")
    print(f"Log-Rank Optimization: {model_name}")
    print(f"{'='*70}")
    
    if 'combined' in model_name.lower():
        X = pd.concat([X_clinical, X_imu], axis=1)
    else:
        X = X_clinical
    
    risk_scores = cph_model.predict_partial_hazard(X)
    risk_percentiles = stats.rankdata(risk_scores, method='average') / len(risk_scores)
    
    results = []
    
    print(f"\nTesting {len(candidate_thresholds)} candidate thresholds...")
    print(f"{'Threshold':<12} {'n_low':<8} {'n_high':<8} {'χ²':<10} {'p-value':<10} {'HR':<10}")
    print("-" * 70)
    
    for threshold in candidate_thresholds:
        risk_groups = pd.Series(['Low'] * len(risk_percentiles))
        risk_groups[risk_percentiles >= threshold] = 'High'
        
        n_low = (risk_groups == 'Low').sum()
        n_high = (risk_groups == 'High').sum()
        
        if n_high < 10 or n_low < 10:
            continue
        
        try:
            lr_result = multivariate_logrank_test(time, risk_groups, event)
            chi2 = lr_result.test_statistic
            p_value = lr_result.p_value
            
            mask_high = risk_groups == 'High'
            df_temp = pd.DataFrame({'risk_group': (mask_high).astype(int),
                                   'time': time,
                                   'event': event})
            cph_temp = CoxPHFitter()
            cph_temp.fit(df_temp, duration_col='time', event_col='event', show_progress=False)
            hr = np.exp(cph_temp.params_['risk_group'])
            
            results.append({
                'threshold': threshold,
                'n_low': n_low,
                'n_high': n_high,
                'chi2': chi2,
                'p_value': p_value,
                'hr': hr
            })
            
            print(f"{threshold:<12.2f} {n_low:<8} {n_high:<8} {chi2:<10.2f} {p_value:<10.4f} {hr:<10.2f}")
            
        except Exception as e:
            continue
    
    results_df = pd.DataFrame(results)
    
    optimal_idx = results_df['chi2'].idxmax()
    optimal = results_df.iloc[optimal_idx]
    
    print(f"\n{'='*70}")
    print("Optimal Threshold:")
    print(f"{'='*70}")
    print(f"  Threshold: {optimal['threshold']:.3f} ({optimal['threshold']*100:.1f}%ile)")
    print(f"  χ² statistic: {optimal['chi2']:.2f} (p = {optimal['p_value']:.4f})")
    print(f"  Hazard ratio: {optimal['hr']:.2f}")
    print(f"  Group sizes: Low={optimal['n_low']}, High={optimal['n_high']}")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(results_df['threshold'], results_df['chi2'], 
                'o-', color='#2E86AB', linewidth=2, markersize=6)
    axes[0].axvline(optimal['threshold'], color='red', linestyle='--', 
                   linewidth=2, label=f"Optimal = {optimal['threshold']:.2f}")
    axes[0].axvline(LOGISTIC_THRESHOLD, color='orange', linestyle=':', 
                   linewidth=2, alpha=0.7, label=f"Logistic = {LOGISTIC_THRESHOLD:.2f}")
    axes[0].set_xlabel('Threshold (Percentile)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Log-Rank χ² Statistic', fontsize=12, fontweight='bold')
    axes[0].set_title('Threshold vs Log-Rank Test Statistic', 
                     fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(results_df['threshold'], results_df['p_value'], 
                'o-', color='#E63946', linewidth=2, markersize=6)
    axes[1].axvline(optimal['threshold'], color='red', linestyle='--', linewidth=2)
    axes[1].axvline(LOGISTIC_THRESHOLD, color='orange', linestyle=':', 
                   linewidth=2, alpha=0.7)
    axes[1].axhline(0.05, color='black', linestyle=':', linewidth=1, 
                   alpha=0.5, label='p = 0.05')
    axes[1].set_xlabel('Threshold (Percentile)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Log-Rank p-value', fontsize=12, fontweight='bold')
    axes[1].set_title('Threshold vs Statistical Significance', 
                     fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)
    axes[1].set_yscale('log')
    
    plt.tight_layout()
    filename = f"logrank_optimization_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {filename}")
    
    results_df.to_csv(output_dir / f"threshold_optimization_{model_name.lower().replace(' ', '_')}.csv", 
                     index=False)
    
    return results_df, optimal


def decision_curve_analysis_survival(X_clinical, X_imu, time, event, 
                                    cph_model, time_horizon, output_dir, model_name):
    """
    Decision curve analysis for survival models.
    """
    print(f"\n{'='*70}")
    print(f"Decision Curve Analysis: {model_name}")
    print(f"At {time_horizon} days")
    print(f"{'='*70}")
    
    if 'combined' in model_name.lower():
        X = pd.concat([X_clinical, X_imu], axis=1)
    else:
        X = X_clinical
    
    risk_scores = cph_model.predict_partial_hazard(X)
    risk_percentiles = stats.rankdata(risk_scores, method='average') / len(risk_scores)
    
    y_t = ((time <= time_horizon) & (event == 1)).astype(int)
    prevalence = y_t.mean()
    
    thresholds = np.arange(0.01, 1.00, 0.01)
    net_benefits = []
    treat_all_benefits = []
    
    for threshold in thresholds:
        y_pred = (risk_percentiles >= threshold).astype(int)
        tp = ((y_pred == 1) & (y_t == 1)).sum()
        fp = ((y_pred == 1) & (y_t == 0)).sum()
        
        n = len(y_t)
        net_benefit = (tp / n) - (fp / n) * (threshold / (1 - threshold))
        net_benefits.append(net_benefit)
        
        nb_all = prevalence - (1 - prevalence) * (threshold / (1 - threshold))
        treat_all_benefits.append(nb_all)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    
    ax.plot(thresholds, net_benefits, linewidth=2.5, 
           label=f'{model_name}', color='#2E86AB')
    ax.plot(thresholds, treat_all_benefits, linewidth=2, linestyle='--',
           label='Treat All', color='#E63946', alpha=0.7)
    ax.axhline(0, color='black', linestyle=':', linewidth=1.5,
              label='Treat None', alpha=0.7)
    
    idx_30 = np.argmin(np.abs(thresholds - LOGISTIC_THRESHOLD))
    ax.axvline(LOGISTIC_THRESHOLD, color='gray', linestyle=':', alpha=0.5,
              label=f'Logistic Optimal ({LOGISTIC_THRESHOLD:.0%})')
    ax.scatter(LOGISTIC_THRESHOLD, net_benefits[idx_30], s=100, color='red', 
              zorder=5, edgecolors='black', linewidth=2)
    
    ax.set_xlabel('Risk Threshold (Percentile)', fontsize=13, fontweight='bold')
    ax.set_ylabel(f'Net Benefit at {time_horizon} Days', fontsize=13, fontweight='bold')
    ax.set_title(f'Decision Curve Analysis: {model_name}', 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    
    plt.tight_layout()
    filename = f"dca_survival_{time_horizon}d_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {filename}")
    
    max_idx = np.argmax(net_benefits)
    optimal_threshold = thresholds[max_idx]
    max_net_benefit = net_benefits[max_idx]
    
    print(f"\nOptimal threshold (max net benefit): {optimal_threshold:.3f}")
    print(f"Maximum net benefit: {max_net_benefit:.4f}")
    print(f"Net benefit at logistic threshold ({LOGISTIC_THRESHOLD:.2f}): {net_benefits[idx_30]:.4f}")
    
    return {
        'thresholds': thresholds,
        'net_benefits': net_benefits,
        'optimal_threshold': optimal_threshold,
        'max_net_benefit': max_net_benefit,
        'nb_at_logistic': net_benefits[idx_30]
    }


def optimal_risk_groups(X_clinical, X_imu, time, event, cph_model, 
                       output_dir, model_name):
    """
    Find optimal number of risk groups.
    """
    print(f"\n{'='*70}")
    print(f"Optimal Risk Group Stratification: {model_name}")
    print(f"{'='*70}")
    
    if 'combined' in model_name.lower():
        X = pd.concat([X_clinical, X_imu], axis=1)
    else:
        X = X_clinical
    
    risk_scores = cph_model.predict_partial_hazard(X)
    
    results = []
    
    for n_groups in [2, 3, 4, 5]:
        quantiles = np.linspace(0, 1, n_groups + 1)
        try:
            risk_groups = pd.qcut(risk_scores, q=quantiles, 
                                 labels=[f'Group {i+1}' for i in range(n_groups)],
                                 duplicates='drop')
        except:
            continue
        
        try:
            lr_result = multivariate_logrank_test(time, risk_groups, event)
            chi2 = lr_result.test_statistic
            p_value = lr_result.p_value
            
            aic = -2 * np.log(p_value) + 2 * (n_groups - 1) if p_value > 0 else np.inf
            
            print(f"\n{n_groups} groups:")
            print(f"  χ² = {chi2:.2f}, p = {p_value:.4f}")
            print(f"  AIC-like criterion = {aic:.2f}")
            
            for group in risk_groups.cat.categories:
                mask = risk_groups == group
                n = mask.sum()
                n_events = event[mask].sum()
                event_rate = n_events / n if n > 0 else 0
                print(f"  {group}: n={n}, events={n_events} ({event_rate:.1%})")
            
            results.append({
                'n_groups': n_groups,
                'chi2': chi2,
                'p_value': p_value,
                'aic': aic
            })
            
        except Exception as e:
            print(f"\n{n_groups} groups: Failed - {e}")
    
    if len(results) == 0:
        print("\n⚠ Could not optimize risk groups")
        return None, None
    
    results_df = pd.DataFrame(results)
    optimal_idx = results_df['chi2'].idxmax()
    optimal_n = results_df.iloc[optimal_idx]['n_groups']
    
    print(f"\n{'='*70}")
    print(f"Optimal number of groups: {optimal_n} (max χ²)")
    print(f"{'='*70}")
    
    return results_df, optimal_n


def plot_kaplan_meier_by_threshold(X_clinical, X_imu, time, event, 
                                   cph_model, threshold, output_dir, model_name):
    """
    Plot Kaplan-Meier curves stratified by threshold using PERCENTILE-BASED stratification.
    """
    print(f"\n  Creating KM curves at {threshold*100:.0f}% threshold...")
    
    if 'combined' in model_name.lower():
        X = pd.concat([X_clinical, X_imu], axis=1)
    else:
        X = X_clinical
    
    risk_scores = cph_model.predict_partial_hazard(X)
    
    # Use percentile ranks
    percentile_ranks = stats.rankdata(risk_scores, method='average') / len(risk_scores)
    
    risk_groups = pd.Series(['Low Risk'] * len(percentile_ranks), index=risk_scores.index)
    risk_groups[percentile_ranks >= threshold] = 'High Risk'
    
    print(f"    Risk group distribution:")
    print(f"      Low Risk:  n={(risk_groups == 'Low Risk').sum()}")
    print(f"      High Risk: n={(risk_groups == 'High Risk').sum()}")
    
    kmf = KaplanMeierFitter()
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    colors = {'Low Risk': '#06A77D', 'High Risk': '#E63946'}
    
    for group in ['Low Risk', 'High Risk']:
        mask = risk_groups == group
        if mask.sum() > 0:
            kmf.fit(time[mask], event[mask], label=f'{group} (n={mask.sum()})')
            kmf.plot_survival_function(ax=ax, ci_show=True, color=colors[group], linewidth=3)
    
    ax.set_xlabel('Days', fontsize=14, fontweight='bold')
    ax.set_ylabel('Survival Probability (Fall-Free)', fontsize=14, fontweight='bold')
    ax.set_title(f'Kaplan-Meier Curves: {model_name}\n'
                f'(Threshold = {threshold*100:.0f}%ile)', 
                fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='lower left')
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    filename = f"kaplan_meier_{model_name.lower().replace(' ', '_')}_threshold_{int(threshold*100)}.png"
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    ✓ Saved: {filename}")
    
    print(f"\n    Risk Group Characteristics:")
    for group in ['Low Risk', 'High Risk']:
        mask = risk_groups == group
        n_total = mask.sum()
        n_falls = event[mask].sum()
        fall_rate = n_falls / n_total if n_total > 0 else 0
        median_time = time[mask].median() if n_total > 0 else 0
        print(f"      {group:12}: n={n_total:3}, falls={n_falls:2} ({fall_rate:5.1%}), "
              f"median time={median_time:.0f} days")
    
    print(f"\n    Log-rank test:")
    try:
        results = multivariate_logrank_test(time, risk_groups, event)
        print(f"      χ² = {results.test_statistic:.2f}")
        print(f"      p-value = {results.p_value:.4f}")
        
        if results.p_value < 0.05:
            print(f"      ✓ Risk groups significantly different (p<0.05)")
        else:
            print(f"      ⚠ Risk groups NOT significantly different (p≥0.05)")
            
        return {
            'threshold': threshold,
            'chi2': results.test_statistic,
            'p_value': results.p_value
        }
    except Exception as e:
        print(f"      ⚠ Could not complete log-rank test: {e}")
        return None


def compare_c_indices_bootstrap(X_clinical, X_imu, time, event, output_dir, n_bootstrap=1000):
    """
    Bootstrap comparison of C-indices with confidence intervals.
    """
    print("\n" + "="*70)
    print("Bootstrap Comparison of C-indices")
    print("="*70)
    
    print(f"\nRunning {n_bootstrap} bootstrap iterations...")
    
    c_clinical = []
    c_combined = []
    c_diff = []
    
    np.random.seed(RANDOM_STATE)
    
    for i in range(n_bootstrap):
        if (i + 1) % 200 == 0:
            print(f"  Progress: {i+1}/{n_bootstrap}")
        
        indices = np.random.choice(len(time), size=len(time), replace=True)
        
        oob_indices = list(set(range(len(time))) - set(indices))
        if len(oob_indices) < 20:
            continue
        
        X_clin_boot = X_clinical.iloc[indices].reset_index(drop=True)
        X_imu_boot = X_imu.iloc[indices].reset_index(drop=True)
        time_boot = time.iloc[indices].reset_index(drop=True)
        event_boot = event.iloc[indices].reset_index(drop=True)
        
        X_clin_oob = X_clinical.iloc[oob_indices].reset_index(drop=True)
        X_imu_oob = X_imu.iloc[oob_indices].reset_index(drop=True)
        time_oob = time.iloc[oob_indices].reset_index(drop=True)
        event_oob = event.iloc[oob_indices].reset_index(drop=True)
        
        try:
            df_clin = X_clin_boot.copy()
            df_clin['time'] = time_boot
            df_clin['event'] = event_boot
            
            cph_clin = CoxPHFitter(penalizer=0.1)
            cph_clin.fit(df_clin, duration_col='time', event_col='event', show_progress=False)
            
            risk_clin = cph_clin.predict_partial_hazard(X_clin_oob)
            c_clin = concordance_index(time_oob, -risk_clin, event_oob)
            
            df_comb = pd.concat([X_clin_boot, X_imu_boot], axis=1)
            df_comb['time'] = time_boot
            df_comb['event'] = event_boot
            
            X_comb_oob = pd.concat([X_clin_oob, X_imu_oob], axis=1)
            
            cph_comb = CoxPHFitter(penalizer=0.1)
            cph_comb.fit(df_comb, duration_col='time', event_col='event', show_progress=False)
            
            risk_comb = cph_comb.predict_partial_hazard(X_comb_oob)
            c_comb = concordance_index(time_oob, -risk_comb, event_oob)
            
            c_clinical.append(c_clin)
            c_combined.append(c_comb)
            c_diff.append(c_comb - c_clin)
            
        except Exception as e:
            continue
    
    c_diff_mean = np.mean(c_diff)
    c_diff_ci_lower = np.percentile(c_diff, 2.5)
    c_diff_ci_upper = np.percentile(c_diff, 97.5)
    p_value = np.sum(np.array(c_diff) <= 0) / len(c_diff)
    
    print(f"\n✓ Bootstrap Results ({len(c_diff)} successful iterations):")
    print(f"  Clinical C-index:    {np.mean(c_clinical):.4f} (±{np.std(c_clinical):.4f})")
    print(f"  Combined C-index:    {np.mean(c_combined):.4f} (±{np.std(c_combined):.4f})")
    print(f"  ΔC-index (mean):     {c_diff_mean:+.4f}")
    print(f"  ΔC-index 95% CI:     [{c_diff_ci_lower:+.4f}, {c_diff_ci_upper:+.4f}]")
    print(f"  p-value:             {p_value:.4f}")
    
    if p_value < 0.05:
        print(f"\n  ✓ ΔC-index is statistically significant (p<0.05)")
    else:
        print(f"\n  ⚠ ΔC-index is NOT statistically significant (p≥0.05)")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(c_diff, bins=50, alpha=0.7, color='#2E86AB', edgecolor='black')
    ax.axvline(c_diff_mean, color='red', linestyle='--', linewidth=2, 
               label=f'Mean ΔC-index: {c_diff_mean:+.4f}')
    ax.axvline(c_diff_ci_lower, color='orange', linestyle=':', linewidth=2,
               label=f'95% CI: [{c_diff_ci_lower:+.4f}, {c_diff_ci_upper:+.4f}]')
    ax.axvline(c_diff_ci_upper, color='orange', linestyle=':', linewidth=2)
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax.set_xlabel('ΔC-index (Combined - Clinical)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    ax.set_title(f'Bootstrap Distribution of ΔC-index (n={len(c_diff)})', 
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'bootstrap_c_index_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: bootstrap_c_index_comparison.png")
    
    return {
        'c_diff_mean': c_diff_mean,
        'c_diff_ci_lower': c_diff_ci_lower,
        'c_diff_ci_upper': c_diff_ci_upper,
        'p_value': p_value,
        'c_clinical': c_clinical,
        'c_combined': c_combined,
        'c_diff': c_diff
    }


def create_threshold_comparison_table(td_roc_results, lr_optimal, dca_results, output_dir):
    """
    Create comprehensive comparison table of different threshold optimization methods.
    """
    print("\n" + "="*70)
    print("THRESHOLD COMPARISON ACROSS METHODS")
    print("="*70)
    
    comparison = pd.DataFrame({
        'Method': [
            'Logistic Regression (Reference)',
            'Time-Dependent ROC (Mean)',
            'Log-Rank Optimization',
            'Decision Curve Analysis (180d)'
        ],
        'Optimal_Threshold': [
            LOGISTIC_THRESHOLD,
            td_roc_results['threshold'].mean(),
            lr_optimal['threshold'],
            dca_results['optimal_threshold']
        ],
        'Criterion': [
            'Youden Index (binary)',
            'Mean Youden (time-dependent)',
            'Max Log-Rank χ²',
            'Max Net Benefit'
        ]
    })
    
    comparison['Difference_from_Logistic'] = comparison['Optimal_Threshold'] - LOGISTIC_THRESHOLD
    
    print("\n" + comparison.to_string(index=False))
    
    # Assess agreement
    threshold_std = comparison['Optimal_Threshold'].std()
    threshold_range = comparison['Optimal_Threshold'].max() - comparison['Optimal_Threshold'].min()
    
    print(f"\nThreshold Statistics:")
    print(f"  Standard deviation: {threshold_std:.3f}")
    print(f"  Range: {threshold_range:.3f}")
    
    if threshold_range < 0.10:
        print(f"\n✓ Excellent agreement across methods")
        print(f"  Recommended threshold: {comparison['Optimal_Threshold'].mean():.3f}")
    elif threshold_range < 0.15:
        print(f"\n✓ Good agreement across methods")
        print(f"  Logistic threshold ({LOGISTIC_THRESHOLD:.2f}) is reasonable for survival analysis")
    else:
        print(f"\n⚠ Substantial variation across methods")
        print(f"  Consider context-specific threshold selection")
    
    comparison.to_csv(output_dir / 'threshold_comparison.csv', index=False)
    print(f"\n✓ Saved: {output_dir / 'threshold_comparison.csv'}")
    
    return comparison


def create_summary_tables(results, bootstrap_results, ph_test_clinical, ph_test_combined, 
                         threshold_comparison, output_dir):
    """
    Create comprehensive summary tables.
    """
    print("\n" + "="*70)
    print("Creating Summary Tables")
    print("="*70)
    
    # Model comparison
    comparison = pd.DataFrame({
        'Model': ['Clinical Only', 'Combined (Clinical + IMU)'],
        'N_predictors': [len(CLINICAL_PREDICTORS), len(CLINICAL_PREDICTORS) + len(IMU_FEATURES)],
        'C-index': [results['c_index_clinical'], results['c_index_combined']],
        'Log-likelihood': [
            results['clinical_model'].log_likelihood_,
            results['combined_model'].log_likelihood_
        ],
        'AIC_partial': [
            results['clinical_model'].AIC_partial_,
            results['combined_model'].AIC_partial_
        ]
    })
    
    comparison.to_csv(output_dir / 'model_comparison.csv', index=False)
    print("  ✓ Saved: model_comparison.csv")
    
    # Statistical tests
    tests = pd.DataFrame({
        'Test': [
            'Likelihood Ratio Test',
            'AIC Comparison (ΔAIC)',
            'Bootstrap ΔC-index',
            'Bootstrap p-value'
        ],
        'Statistic': [
            f"χ²={results['lr_statistic']:.2f}, df={len(IMU_FEATURES)}",
            f"{results['aic_diff']:+.2f}",
            f"{bootstrap_results['c_diff_mean']:+.4f}",
            f"{bootstrap_results['p_value']:.4f}"
        ],
        'Result': [
            'Combined better' if results['lr_pvalue'] < 0.05 else 'Not significant',
            'Combined preferred' if results['aic_diff'] > 2 else 'Models comparable',
            f"95% CI: [{bootstrap_results['c_diff_ci_lower']:+.4f}, {bootstrap_results['c_diff_ci_upper']:+.4f}]",
            'Significant' if bootstrap_results['p_value'] < 0.05 else 'Not significant'
        ]
    })
    
    tests.to_csv(output_dir / 'statistical_tests.csv', index=False)
    print("  ✓ Saved: statistical_tests.csv")
    
    # IMU feature hazard ratios
    imu_summary = results['combined_model'].summary.loc[IMU_FEATURES]
    imu_summary = imu_summary[['exp(coef)', 'exp(coef) lower 95%', 'exp(coef) upper 95%', 'p']]
    imu_summary.columns = ['Hazard_Ratio', 'HR_CI_Lower', 'HR_CI_Upper', 'p_value']
    imu_summary['Significant'] = imu_summary['p_value'] < 0.05
    imu_summary = imu_summary.sort_values('p_value')
    
    imu_summary.to_csv(output_dir / 'imu_feature_hazard_ratios.csv')
    print("  ✓ Saved: imu_feature_hazard_ratios.csv")
    
    print(f"\n{'='*70}")
    print("Model Comparison Summary:")
    print(f"{'='*70}")
    print(comparison.to_string(index=False))
    
    print(f"\n{'='*70}")
    print("Statistical Tests Summary:")
    print(f"{'='*70}")
    print(tests.to_string(index=False))
    
    print(f"\n{'='*70}")
    print("IMU Feature Hazard Ratios:")
    print(f"{'='*70}")
    for idx, row in imu_summary.iterrows():
        sig = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else ""
        print(f"  {idx:20s}: HR={row['Hazard_Ratio']:.3f} "
              f"(95% CI: {row['HR_CI_Lower']:.3f}-{row['HR_CI_Upper']:.3f}), "
              f"p={row['p_value']:.4f} {sig}")


def main():
    """
    Main survival analysis pipeline with comprehensive threshold optimization.
    """
    print("\n" + "#"*70)
    print("COMPREHENSIVE SURVIVAL ANALYSIS")
    print("#"*70)
    print(f"Reference threshold (from logistic): {LOGISTIC_THRESHOLD*100:.0f}%")
    print(f"Maximum follow-up: {MAX_TIME} days")
    print("#"*70)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    result = load_and_prepare_survival_data()
    if result[0] is None:
        print("\n❌ Cannot proceed without time variable")
        return
    
    X_clinical, X_imu, time, event = result
    
    # Fit Cox models
    results = fit_cox_models(X_clinical, X_imu, time, event)
    
    # Test proportional hazards assumptions
    print("\n" + "#"*70)
    print("PROPORTIONAL HAZARDS ASSUMPTION TESTING")
    print("#"*70)
    
    ph_test_clinical = test_proportional_hazards_assumption(
        results['clinical_model'],
        results['df_clinical'],
        'Clinical Only',
        OUTPUT_DIR
    )
    
    ph_test_combined = test_proportional_hazards_assumption(
        results['combined_model'],
        results['df_combined'],
        'Combined Model',
        OUTPUT_DIR
    )
    
    # Plot hazard ratios
    print("\n" + "="*70)
    print("Creating Hazard Ratio Plots")
    print("="*70)
    
    plot_hazard_ratios(results['clinical_model'], OUTPUT_DIR, 'Clinical Only')
    plot_hazard_ratios(results['combined_model'], OUTPUT_DIR, 'Combined Model')
    
    # ===================================================================
    # THRESHOLD OPTIMIZATION
    # ===================================================================
    print("\n" + "#"*70)
    print("THRESHOLD OPTIMIZATION FOR SURVIVAL ANALYSIS")
    print("#"*70)
    
    # Method 1: Time-dependent ROC
    print("\n" + "="*70)
    print("METHOD 1: TIME-DEPENDENT ROC ANALYSIS")
    print("="*70)
    
    td_roc_clinical = time_dependent_roc_analysis(
        X_clinical, X_imu, time, event,
        results['clinical_model'], TIME_POINTS,
        OUTPUT_DIR, 'Clinical Only'
    )
    
    td_roc_combined = time_dependent_roc_analysis(
        X_clinical, X_imu, time, event,
        results['combined_model'], TIME_POINTS,
        OUTPUT_DIR, 'Combined Model'
    )
    
    # Method 2: Log-rank optimization
    print("\n" + "="*70)
    print("METHOD 2: LOG-RANK TEST OPTIMIZATION")
    print("="*70)
    
    lr_results_clinical, lr_optimal_clinical = optimize_threshold_logrank(
        X_clinical, X_imu, time, event,
        results['clinical_model'], CANDIDATE_THRESHOLDS,
        OUTPUT_DIR, 'Clinical Only'
    )
    
    lr_results_combined, lr_optimal_combined = optimize_threshold_logrank(
        X_clinical, X_imu, time, event,
        results['combined_model'], CANDIDATE_THRESHOLDS,
        OUTPUT_DIR, 'Combined Model'
    )
    
    # Method 3: Decision curve analysis
    print("\n" + "="*70)
    print("METHOD 3: DECISION CURVE ANALYSIS")
    print("="*70)
    
    dca_clinical = decision_curve_analysis_survival(
        X_clinical, X_imu, time, event,
        results['clinical_model'], 180,
        OUTPUT_DIR, 'Clinical Only'
    )
    
    dca_combined = decision_curve_analysis_survival(
        X_clinical, X_imu, time, event,
        results['combined_model'], 180,
        OUTPUT_DIR, 'Combined Model'
    )
    
    # Method 4: Optimal risk groups
    print("\n" + "="*70)
    print("METHOD 4: OPTIMAL RISK GROUP STRATIFICATION")
    print("="*70)
    
    risk_groups_clinical, optimal_n_clinical = optimal_risk_groups(
        X_clinical, X_imu, time, event,
        results['clinical_model'],
        OUTPUT_DIR, 'Clinical Only'
    )
    
    risk_groups_combined, optimal_n_combined = optimal_risk_groups(
        X_clinical, X_imu, time, event,
        results['combined_model'],
        OUTPUT_DIR, 'Combined Model'
    )
    
    # Create threshold comparison table
    threshold_comparison = create_threshold_comparison_table(
        td_roc_combined, lr_optimal_combined, dca_combined, OUTPUT_DIR
    )
    
    # ===================================================================
    # KAPLAN-MEIER CURVES
    # ===================================================================
    print("\n" + "="*70)
    print("Creating Kaplan-Meier Curves")
    print("="*70)
    
    # At logistic threshold (reference)
    print(f"\nAt logistic optimal threshold ({LOGISTIC_THRESHOLD*100:.0f}%):")
    km_clin_logistic = plot_kaplan_meier_by_threshold(
        X_clinical, X_imu, time, event,
        results['clinical_model'], LOGISTIC_THRESHOLD,
        OUTPUT_DIR, 'Clinical Only'
    )
    
    km_comb_logistic = plot_kaplan_meier_by_threshold(
        X_clinical, X_imu, time, event,
        results['combined_model'], LOGISTIC_THRESHOLD,
        OUTPUT_DIR, 'Combined Model'
    )
    
    # At survival-optimal threshold
    survival_optimal = lr_optimal_combined['threshold']
    if abs(survival_optimal - LOGISTIC_THRESHOLD) > 0.05:
        print(f"\nAt survival optimal threshold ({survival_optimal*100:.0f}%):")
        km_comb_survival = plot_kaplan_meier_by_threshold(
            X_clinical, X_imu, time, event,
            results['combined_model'], survival_optimal,
            OUTPUT_DIR, 'Combined Model Survival Optimal'
        )
    
    # Bootstrap validation
    bootstrap_results = compare_c_indices_bootstrap(
        X_clinical, X_imu, time, event, OUTPUT_DIR,
        n_bootstrap=N_BOOTSTRAP
    )
    
    # Create summary tables
    create_summary_tables(results, bootstrap_results, ph_test_clinical, 
                         ph_test_combined, threshold_comparison, OUTPUT_DIR)
    
    # ===================================================================
    # FINAL SUMMARY
    # ===================================================================
    print("\n" + "="*70)
    print("SURVIVAL ANALYSIS COMPLETE")
    print("="*70)
    
    print(f"\n{'='*70}")
    print("KEY FINDINGS:")
    print(f"{'='*70}")
    
    print(f"\n1. Model Comparison:")
    print(f"   Apparent C-index: Clinical={results['c_index_clinical']:.4f}, "
          f"Combined={results['c_index_combined']:.4f}")
    print(f"   ΔC-index: {results['c_index_diff']:+.4f}")
    print(f"   Likelihood Ratio: χ²={results['lr_statistic']:.2f}, p={results['lr_pvalue']:.4f}")
    print(f"   {'✓ Combined significantly better' if results['lr_pvalue'] < 0.05 else '⚠ Not significant'}")
    
    print(f"\n2. Bootstrap Validation:")
    print(f"   Optimism-corrected ΔC-index: {bootstrap_results['c_diff_mean']:+.4f} "
          f"(95% CI: [{bootstrap_results['c_diff_ci_lower']:+.4f}, {bootstrap_results['c_diff_ci_upper']:+.4f}])")
    print(f"   p-value: {bootstrap_results['p_value']:.4f}")
    print(f"   {'✓ Significant' if bootstrap_results['p_value'] < 0.05 else '⚠ Not significant'}")
    
    if results['lr_pvalue'] < 0.05 and bootstrap_results['p_value'] >= 0.05:
        print(f"\n   ⚠️  IMPORTANT: Discrepancy between apparent and bootstrap!")
        print(f"   Apparent performance overly optimistic - external validation needed")
    
    print(f"\n3. Threshold Optimization:")
    print(f"   Logistic optimal (reference): {LOGISTIC_THRESHOLD:.3f}")
    print(f"   Time-dependent ROC (mean):    {td_roc_combined['threshold'].mean():.3f}")
    print(f"   Log-rank optimization:        {lr_optimal_combined['threshold']:.3f}")
    print(f"   Decision curve (180d):        {dca_combined['optimal_threshold']:.3f}")
    
    threshold_range = threshold_comparison['Optimal_Threshold'].max() - threshold_comparison['Optimal_Threshold'].min()
    if threshold_range < 0.10:
        print(f"\n   ✓ Thresholds consistent across methods (range={threshold_range:.3f})")
        print(f"   Logistic threshold ({LOGISTIC_THRESHOLD:.2f}) appropriate for survival analysis")
    else:
        print(f"\n   ⚠ Threshold variation detected (range={threshold_range:.3f})")
        print(f"   Consider survival-specific threshold: {lr_optimal_combined['threshold']:.2f}")
    
    print(f"\n4. Model Selection Recommendation:")
    if results['aic_diff'] > 2 and (results['lr_pvalue'] < 0.05 or bootstrap_results['p_value'] < 0.10):
        print(f"   ✓ COMBINED MODEL RECOMMENDED")
        print(f"   Rationale: Superior AIC (ΔAIC={results['aic_diff']:+.2f}), "
              f"statistically improved discrimination")
    elif results['aic_diff'] > 2:
        print(f"   ⚠ COMBINED MODEL PREFERRED (with caution)")
        print(f"   Rationale: Superior AIC but bootstrap not significant")
        print(f"   Recommend: External validation before clinical use")
    else:
        print(f"   ⚠ MODELS COMPARABLE")
        print(f"   Rationale: Similar AIC and discrimination")
        print(f"   Clinical model may be preferred for simplicity")
    
    print(f"\n✓ All results saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  • model_comparison.csv")
    print("  • statistical_tests.csv")
    print("  • imu_feature_hazard_ratios.csv")
    print("  • threshold_comparison.csv")
    print("  • threshold_optimization_*.csv")
    print("  • hazard_ratios_*.png")
    print("  • schoenfeld_residuals_*.png")
    print("  • time_dependent_roc_*.png")
    print("  • logrank_optimization_*.png")
    print("  • dca_survival_*.png")
    print("  • kaplan_meier_*.png")
    print("  • bootstrap_c_index_comparison.png")


if __name__ == "__main__":
    main()