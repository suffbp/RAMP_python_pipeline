"""
ENHANCED FALL RISK ANALYSIS
Adds: Confusion matrices, NRI with CIs, and DCA with CIs
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, ElasticNetCV
from sklearn.metrics import (roc_auc_score, brier_score_loss, log_loss, 
                             roc_curve, confusion_matrix)
from sklearn.utils import resample
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==================================================================
# CONFIGURATION
# ==================================================================
DATA_FILE = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/RAMP_master.csv")
OUTPUT_DIR = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/corrected_analysis")

CLINICAL_PREDICTORS = [
    'agecat', 'risk_depression_any', 'risk_anemia_any',
    'frid_opioids_any', 'frid_oral_hypoglycaemics_any',
    'frid_antihistamines_any', 'lone', 'isol', 'p6fallcat'
]

IMU_PREDICTORS = [
    'si_domfrqgy', 'si_bnd051gy', 'st_bnd005ac', 'st_dur_s'
]

OUTCOME = 'anyfall'
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 5
RANDOM_STATE = 42
L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]
MAX_ITER = 10000
N_BOOTSTRAP = 1000

# UPDATED THRESHOLDS as requested
RISK_THRESHOLDS = [0.2, 0.3, 0.4, 0.54]

# ==================================================================
# NEW FUNCTIONS FOR CONFUSION MATRICES, NRI, AND DCA
# ==================================================================

def calculate_confusion_matrix_at_threshold(y_true, y_pred_proba, threshold):
    """
    Calculate confusion matrix at a specific threshold.
    Returns dict with TN, FP, FN, TP and derived metrics.
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Calculate metrics
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    return {
        'threshold': threshold,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'ppv': ppv,
        'npv': npv,
        'accuracy': accuracy
    }


def calculate_nri(y_true, y_pred_old, y_pred_new, thresholds):
    """
    Calculate categorical Net Reclassification Improvement.
    
    Parameters:
    -----------
    y_true : array-like
        True binary outcomes
    y_pred_old : array-like
        Predicted probabilities from baseline model (clinical)
    y_pred_new : array-like
        Predicted probabilities from new model (combined)
    thresholds : list
        Risk category thresholds
        
    Returns:
    --------
    dict with event NRI, non-event NRI, and total NRI
    """
    y_true = np.array(y_true)
    y_pred_old = np.array(y_pred_old)
    y_pred_new = np.array(y_pred_new)
    
    # Create risk categories
    def categorize(probs, thresholds):
        cats = np.zeros(len(probs), dtype=int)
        for i, thresh in enumerate(sorted(thresholds)):
            cats[probs >= thresh] = i + 1
        return cats
    
    old_cats = categorize(y_pred_old, thresholds)
    new_cats = categorize(y_pred_new, thresholds)
    
    # Event NRI (among cases)
    events = y_true == 1
    n_events = events.sum()
    
    if n_events > 0:
        up_events = ((new_cats > old_cats) & events).sum()
        down_events = ((new_cats < old_cats) & events).sum()
        event_nri = (up_events - down_events) / n_events
    else:
        event_nri = 0
        up_events = down_events = 0
    
    # Non-event NRI (among controls)
    nonevents = y_true == 0
    n_nonevents = nonevents.sum()
    
    if n_nonevents > 0:
        up_nonevents = ((new_cats > old_cats) & nonevents).sum()
        down_nonevents = ((new_cats < old_cats) & nonevents).sum()
        nonevent_nri = (down_nonevents - up_nonevents) / n_nonevents
    else:
        nonevent_nri = 0
        up_nonevents = down_nonevents = 0
    
    # Total NRI
    total_nri = event_nri + nonevent_nri
    
    return {
        'event_nri': event_nri,
        'nonevent_nri': nonevent_nri,
        'total_nri': total_nri,
        'n_events': n_events,
        'n_nonevents': n_nonevents,
        'up_events': up_events,
        'down_events': down_events,
        'up_nonevents': up_nonevents,
        'down_nonevents': down_nonevents
    }


def bootstrap_nri(y_true, y_pred_old, y_pred_new, thresholds, n_bootstrap=1000):
    """
    Bootstrap confidence intervals for NRI.
    """
    print(f"\n  Bootstrapping NRI ({n_bootstrap} iterations)...")
    
    event_nris = []
    nonevent_nris = []
    total_nris = []
    
    n = len(y_true)
    for i in range(n_bootstrap):
        if (i + 1) % 200 == 0:
            print(f"    Progress: {i+1}/{n_bootstrap}")
        
        # Bootstrap sample
        indices = resample(range(n), n_samples=n, random_state=i)
        
        nri_boot = calculate_nri(
            y_true[indices],
            y_pred_old[indices],
            y_pred_new[indices],
            thresholds
        )
        
        event_nris.append(nri_boot['event_nri'])
        nonevent_nris.append(nri_boot['nonevent_nri'])
        total_nris.append(nri_boot['total_nri'])
    
    return {
        'event_nri_ci': np.percentile(event_nris, [2.5, 97.5]),
        'nonevent_nri_ci': np.percentile(nonevent_nris, [2.5, 97.5]),
        'total_nri_ci': np.percentile(total_nris, [2.5, 97.5])
    }


def calculate_net_benefit(y_true, y_pred_proba, threshold):
    """
    Calculate net benefit for decision curve analysis.
    
    Net Benefit = (TP/n) - (FP/n) * (threshold / (1 - threshold))
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    n = len(y_true)
    net_benefit = (tp / n) - (fp / n) * (threshold / (1 - threshold))
    
    return net_benefit


def decision_curve_analysis(y_true, y_pred_proba, threshold_range=None):
    """
    Perform decision curve analysis.
    
    Parameters:
    -----------
    y_true : array-like
        True binary outcomes
    y_pred_proba : array-like
        Predicted probabilities
    threshold_range : array-like, optional
        Range of thresholds to evaluate (default: 0.01 to 0.99)
        
    Returns:
    --------
    DataFrame with thresholds and net benefits
    """
    if threshold_range is None:
        threshold_range = np.arange(0.01, 1.00, 0.01)
    
    net_benefits = []
    treat_all_benefits = []
    treat_none_benefits = []
    
    prevalence = y_true.mean()
    
    for threshold in threshold_range:
        # Model net benefit
        nb_model = calculate_net_benefit(y_true, y_pred_proba, threshold)
        
        # Treat all strategy
        nb_all = prevalence - (1 - prevalence) * (threshold / (1 - threshold))
        
        # Treat none strategy (always 0)
        nb_none = 0
        
        net_benefits.append(nb_model)
        treat_all_benefits.append(nb_all)
        treat_none_benefits.append(nb_none)
    
    return pd.DataFrame({
        'threshold': threshold_range,
        'net_benefit': net_benefits,
        'treat_all': treat_all_benefits,
        'treat_none': treat_none_benefits
    })


def bootstrap_net_benefit(y_true, y_pred_proba, threshold_range=None, n_bootstrap=1000):
    """
    Bootstrap confidence intervals for net benefit curve.
    """
    print(f"\n  Bootstrapping net benefit ({n_bootstrap} iterations)...")
    
    if threshold_range is None:
        threshold_range = np.arange(0.01, 1.00, 0.01)
    
    n = len(y_true)
    all_net_benefits = []
    
    for i in range(n_bootstrap):
        if (i + 1) % 200 == 0:
            print(f"    Progress: {i+1}/{n_bootstrap}")
        
        # Bootstrap sample
        indices = resample(range(n), n_samples=n, random_state=i)
        
        dca_boot = decision_curve_analysis(
            y_true[indices],
            y_pred_proba[indices],
            threshold_range
        )
        
        all_net_benefits.append(dca_boot['net_benefit'].values)
    
    all_net_benefits = np.array(all_net_benefits)
    
    # Calculate confidence intervals
    ci_lower = np.percentile(all_net_benefits, 2.5, axis=0)
    ci_upper = np.percentile(all_net_benefits, 97.5, axis=0)
    
    return {
        'threshold': threshold_range,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper
    }


# ==================================================================
# ENHANCED NESTED CV WITH NEW METRICS
# ==================================================================

def nested_cv_analysis_enhanced(X_clinical, X_imu, y):
    """
    Enhanced nested cross-validation with confusion matrices, NRI, and DCA.
    """
    print("\n" + "="*70)
    print("ENHANCED NESTED CROSS-VALIDATION")
    print("="*70)
    
    outer_cv = StratifiedKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    
    results = {
        'clinical': [],
        'combined': [],
        'confusion_matrices': [],
        'nri': [],
        'dca': []
    }
    
    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X_clinical, y), 1):
        print(f"\n{'='*70}")
        print(f"FOLD {fold}/{N_OUTER_FOLDS}")
        print('='*70)
        
        # Split data
        X_clin_train = X_clinical.iloc[train_idx]
        X_clin_test = X_clinical.iloc[test_idx]
        X_imu_train = X_imu.iloc[train_idx]
        X_imu_test = X_imu.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]
        
        print(f"  Train: {len(y_train)} ({y_train.sum()} events, {y_train.mean()*100:.1f}%)")
        print(f"  Test:  {len(y_test)} ({y_test.sum()} events, {y_test.mean()*100:.1f}%)")
        
        # Clinical model
        clin_results = fit_penalized_logistic(
            X_clin_train, y_train, X_clin_test, y_test
        )
        
        # Combined model
        X_combined_train = pd.concat([X_clin_train, X_imu_train], axis=1)
        X_combined_test = pd.concat([X_clin_test, X_imu_test], axis=1)
        
        comb_results = fit_penalized_logistic(
            X_combined_train, y_train, X_combined_test, y_test
        )
        
        print(f"\n  Clinical AUC: {clin_results['auc']:.4f}")
        print(f"  Combined AUC: {comb_results['auc']:.4f}")
        print(f"  Improvement:  {comb_results['auc'] - clin_results['auc']:+.4f}")
        
        # Calculate confusion matrices at each threshold
        print(f"\n  Confusion Matrices:")
        fold_cm = []
        for threshold in RISK_THRESHOLDS:
            cm_clin = calculate_confusion_matrix_at_threshold(
                y_test, clin_results['y_pred_proba'], threshold
            )
            cm_comb = calculate_confusion_matrix_at_threshold(
                y_test, comb_results['y_pred_proba'], threshold
            )
            
            print(f"\n    Threshold = {threshold:.2f}")
            print(f"      Clinical: Sens={cm_clin['sensitivity']:.3f}, "
                  f"Spec={cm_clin['specificity']:.3f}, PPV={cm_clin['ppv']:.3f}")
            print(f"      Combined: Sens={cm_comb['sensitivity']:.3f}, "
                  f"Spec={cm_comb['specificity']:.3f}, PPV={cm_comb['ppv']:.3f}")
            
            fold_cm.append({
                'fold': fold,
                'model': 'clinical',
                **cm_clin
            })
            fold_cm.append({
                'fold': fold,
                'model': 'combined',
                **cm_comb
            })
        
        results['confusion_matrices'].extend(fold_cm)
        
        # Calculate NRI
        nri = calculate_nri(
            y_test.values,
            clin_results['y_pred_proba'],
            comb_results['y_pred_proba'],
            RISK_THRESHOLDS
        )
        
        print(f"\n  NRI (using thresholds {RISK_THRESHOLDS}):")
        print(f"    Event NRI:    {nri['event_nri']:+.4f} "
              f"({nri['up_events']} up, {nri['down_events']} down / {nri['n_events']} events)")
        print(f"    Non-event NRI: {nri['nonevent_nri']:+.4f} "
              f"({nri['down_nonevents']} correct down, {nri['up_nonevents']} incorrect up / "
              f"{nri['n_nonevents']} non-events)")
        print(f"    Total NRI:     {nri['total_nri']:+.4f}")
        
        results['nri'].append({
            'fold': fold,
            **nri
        })
        
        # Decision curve analysis
        dca_clin = decision_curve_analysis(y_test.values, clin_results['y_pred_proba'])
        dca_comb = decision_curve_analysis(y_test.values, comb_results['y_pred_proba'])
        
        results['dca'].append({
            'fold': fold,
            'clinical': dca_clin,
            'combined': dca_comb
        })
        
        # Store fold results
        results['clinical'].append({
            'fold': fold,
            'y_true': y_test.values,
            'y_pred_proba': clin_results['y_pred_proba'],
            **{k: v for k, v in clin_results.items() if k not in ['model', 'scaler', 'y_pred_proba', 'y_pred']}
        })
        
        results['combined'].append({
            'fold': fold,
            'y_true': y_test.values,
            'y_pred_proba': comb_results['y_pred_proba'],
            **{k: v for k, v in comb_results.items() if k not in ['model', 'scaler', 'y_pred_proba', 'y_pred']}
        })
    
    return results


def aggregate_and_bootstrap(results):
    """
    Aggregate results across folds and calculate bootstrap CIs for NRI and DCA.
    """
    print("\n" + "="*70)
    print("AGGREGATING RESULTS & BOOTSTRAPPING CIs")
    print("="*70)
    
    # Combine all test fold predictions
    all_y_true = np.concatenate([r['y_true'] for r in results['clinical']])
    all_y_pred_clin = np.concatenate([r['y_pred_proba'] for r in results['clinical']])
    all_y_pred_comb = np.concatenate([r['y_pred_proba'] for r in results['combined']])
    
    print(f"\nTotal test samples: {len(all_y_true)}")
    print(f"Total events: {all_y_true.sum()} ({all_y_true.mean()*100:.1f}%)")
    
    # ==================================================================
    # NRI with Bootstrap CIs
    # ==================================================================
    print("\n" + "-"*70)
    print("NET RECLASSIFICATION IMPROVEMENT (NRI)")
    print("-"*70)
    
    nri_overall = calculate_nri(
        all_y_true,
        all_y_pred_clin,
        all_y_pred_comb,
        RISK_THRESHOLDS
    )
    
    nri_cis = bootstrap_nri(
        all_y_true,
        all_y_pred_clin,
        all_y_pred_comb,
        RISK_THRESHOLDS,
        n_bootstrap=N_BOOTSTRAP
    )
    
    print(f"\nRisk thresholds: {RISK_THRESHOLDS}")
    print(f"\nEvent NRI:     {nri_overall['event_nri']:+.4f} "
          f"(95% CI: [{nri_cis['event_nri_ci'][0]:+.4f}, {nri_cis['event_nri_ci'][1]:+.4f}])")
    print(f"Non-event NRI: {nri_overall['nonevent_nri']:+.4f} "
          f"(95% CI: [{nri_cis['nonevent_nri_ci'][0]:+.4f}, {nri_cis['nonevent_nri_ci'][1]:+.4f}])")
    print(f"Total NRI:     {nri_overall['total_nri']:+.4f} "
          f"(95% CI: [{nri_cis['total_nri_ci'][0]:+.4f}, {nri_cis['total_nri_ci'][1]:+.4f}])")
    
    # ==================================================================
    # DCA with Bootstrap CIs
    # ==================================================================
    print("\n" + "-"*70)
    print("DECISION CURVE ANALYSIS (DCA)")
    print("-"*70)
    
    dca_clin = decision_curve_analysis(all_y_true, all_y_pred_clin)
    dca_comb = decision_curve_analysis(all_y_true, all_y_pred_comb)
    
    print("\nBootstrapping net benefit curves...")
    dca_clin_boot = bootstrap_net_benefit(
        all_y_true,
        all_y_pred_clin,
        threshold_range=dca_clin['threshold'].values,
        n_bootstrap=N_BOOTSTRAP
    )
    
    dca_comb_boot = bootstrap_net_benefit(
        all_y_true,
        all_y_pred_comb,
        threshold_range=dca_comb['threshold'].values,
        n_bootstrap=N_BOOTSTRAP
    )
    
    print("✓ Bootstrap complete")
    
    return {
        'nri': {
            'overall': nri_overall,
            'cis': nri_cis
        },
        'dca': {
            'clinical': dca_clin,
            'combined': dca_comb,
            'clinical_boot': dca_clin_boot,
            'combined_boot': dca_comb_boot
        }
    }


# ==================================================================
# VISUALIZATION FUNCTIONS
# ==================================================================

def plot_confusion_matrices(cm_df, output_dir):
    """
    Create detailed confusion matrix tables.
    """
    print("\nCreating confusion matrix visualizations...")
    
    fig, axes = plt.subplots(2, len(RISK_THRESHOLDS), figsize=(16, 8))
    fig.suptitle('Confusion Matrices by Threshold', fontsize=16, y=1.02)
    
    for i, threshold in enumerate(RISK_THRESHOLDS):
        # Clinical model
        cm_data_clin = cm_df[(cm_df['model'] == 'clinical') & 
                             (cm_df['threshold'] == threshold)]
        
        # Average across folds
        tn_avg = cm_data_clin['tn'].mean()
        fp_avg = cm_data_clin['fp'].mean()
        fn_avg = cm_data_clin['fn'].mean()
        tp_avg = cm_data_clin['tp'].mean()
        
        cm_array_clin = np.array([[tn_avg, fp_avg], [fn_avg, tp_avg]])
        
        sns.heatmap(cm_array_clin, annot=True, fmt='.1f', cmap='Blues',
                   xticklabels=['Pred Neg', 'Pred Pos'],
                   yticklabels=['True Neg', 'True Pos'],
                   ax=axes[0, i], cbar=False)
        axes[0, i].set_title(f'Clinical\nThreshold = {threshold:.2f}')
        
        # Add metrics
        sens = cm_data_clin['sensitivity'].mean()
        spec = cm_data_clin['specificity'].mean()
        axes[0, i].text(0.5, -0.15, f'Sens: {sens:.3f}\nSpec: {spec:.3f}',
                       transform=axes[0, i].transAxes, ha='center', fontsize=9)
        
        # Combined model
        cm_data_comb = cm_df[(cm_df['model'] == 'combined') & 
                             (cm_df['threshold'] == threshold)]
        
        tn_avg = cm_data_comb['tn'].mean()
        fp_avg = cm_data_comb['fp'].mean()
        fn_avg = cm_data_comb['fn'].mean()
        tp_avg = cm_data_comb['tp'].mean()
        
        cm_array_comb = np.array([[tn_avg, fp_avg], [fn_avg, tp_avg]])
        
        sns.heatmap(cm_array_comb, annot=True, fmt='.1f', cmap='Greens',
                   xticklabels=['Pred Neg', 'Pred Pos'],
                   yticklabels=['True Neg', 'True Pos'],
                   ax=axes[1, i], cbar=False)
        axes[1, i].set_title(f'Combined\nThreshold = {threshold:.2f}')
        
        sens = cm_data_comb['sensitivity'].mean()
        spec = cm_data_comb['specificity'].mean()
        axes[1, i].text(0.5, -0.15, f'Sens: {sens:.3f}\nSpec: {spec:.3f}',
                       transform=axes[1, i].transAxes, ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {output_dir / 'confusion_matrices.png'}")


def plot_decision_curves(dca_results, output_dir):
    """
    Plot decision curves with 95% CIs.
    """
    print("\nCreating decision curve plots...")
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    dca_clin = dca_results['clinical']
    dca_comb = dca_results['combined']
    dca_clin_boot = dca_results['clinical_boot']
    dca_comb_boot = dca_results['combined_boot']
    
    thresholds = dca_clin['threshold'].values
    
    # Clinical model with CI
    ax.plot(thresholds, dca_clin['net_benefit'], 'b-', linewidth=2, 
            label='Clinical Model', alpha=0.8)
    ax.fill_between(thresholds, dca_clin_boot['ci_lower'], dca_clin_boot['ci_upper'],
                    color='blue', alpha=0.2, label='Clinical 95% CI')
    
    # Combined model with CI
    ax.plot(thresholds, dca_comb['net_benefit'], 'g-', linewidth=2,
            label='Combined Model', alpha=0.8)
    ax.fill_between(thresholds, dca_comb_boot['ci_lower'], dca_comb_boot['ci_upper'],
                    color='green', alpha=0.2, label='Combined 95% CI')
    
    # Treat all and treat none strategies
    ax.plot(thresholds, dca_clin['treat_all'], 'k--', linewidth=1.5, 
            label='Treat All', alpha=0.6)
    ax.plot(thresholds, dca_clin['treat_none'], 'k:', linewidth=1.5,
            label='Treat None', alpha=0.6)
    
    # Add vertical lines for risk thresholds
    for threshold in RISK_THRESHOLDS:
        ax.axvline(x=threshold, color='gray', linestyle=':', alpha=0.3)
    
    ax.set_xlabel('Threshold Probability', fontsize=12)
    ax.set_ylabel('Net Benefit', fontsize=12)
    ax.set_title('Decision Curve Analysis with 95% Confidence Intervals', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    
    plt.tight_layout()
    plt.savefig(output_dir / 'decision_curve_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {output_dir / 'decision_curve_analysis.png'}")


def save_detailed_results(results, bootstrap_results, cm_df, output_dir):
    """
    Save all detailed results to CSV files.
    """
    print("\n" + "="*70)
    print("SAVING DETAILED RESULTS")
    print("="*70)
    
    # Confusion matrices
    cm_summary = cm_df.groupby(['model', 'threshold']).agg({
        'tn': ['mean', 'std'],
        'fp': ['mean', 'std'],
        'fn': ['mean', 'std'],
        'tp': ['mean', 'std'],
        'sensitivity': ['mean', 'std'],
        'specificity': ['mean', 'std'],
        'ppv': ['mean', 'std'],
        'npv': ['mean', 'std'],
        'accuracy': ['mean', 'std']
    }).round(4)
    
    cm_summary.to_csv(output_dir / 'confusion_matrices_summary.csv')
    print(f"✓ {output_dir / 'confusion_matrices_summary.csv'}")
    
    # Full confusion matrix data
    cm_df.to_csv(output_dir / 'confusion_matrices_full.csv', index=False)
    print(f"✓ {output_dir / 'confusion_matrices_full.csv'}")
    
    # NRI results
    nri_data = bootstrap_results['nri']
    nri_df = pd.DataFrame({
        'metric': ['Event NRI', 'Non-event NRI', 'Total NRI'],
        'value': [
            nri_data['overall']['event_nri'],
            nri_data['overall']['nonevent_nri'],
            nri_data['overall']['total_nri']
        ],
        'ci_lower': [
            nri_data['cis']['event_nri_ci'][0],
            nri_data['cis']['nonevent_nri_ci'][0],
            nri_data['cis']['total_nri_ci'][0]
        ],
        'ci_upper': [
            nri_data['cis']['event_nri_ci'][1],
            nri_data['cis']['nonevent_nri_ci'][1],
            nri_data['cis']['total_nri_ci'][1]
        ]
    })
    nri_df.to_csv(output_dir / 'nri_results.csv', index=False)
    print(f"✓ {output_dir / 'nri_results.csv'}")
    
    # DCA results
    dca_results = bootstrap_results['dca']
    
    dca_clin_full = dca_results['clinical'].copy()
    dca_clin_full['ci_lower'] = dca_results['clinical_boot']['ci_lower']
    dca_clin_full['ci_upper'] = dca_results['clinical_boot']['ci_upper']
    dca_clin_full['model'] = 'clinical'
    
    dca_comb_full = dca_results['combined'].copy()
    dca_comb_full['ci_lower'] = dca_results['combined_boot']['ci_lower']
    dca_comb_full['ci_upper'] = dca_results['combined_boot']['ci_upper']
    dca_comb_full['model'] = 'combined'
    
    dca_full = pd.concat([dca_clin_full, dca_comb_full], ignore_index=True)
    dca_full.to_csv(output_dir / 'decision_curve_analysis.csv', index=False)
    print(f"✓ {output_dir / 'decision_curve_analysis.csv'}")


# ==================================================================
# KEEP EXISTING FUNCTIONS (load_data, calculate_vif, fit_penalized_logistic, etc.)
# ==================================================================

def load_data():
    """Load and prepare data."""
    print("="*70)
    print("LOADING DATA")
    print("="*70)
    
    df = pd.read_csv(DATA_FILE)
    print(f"\nLoaded: {len(df)} participants")
    
    all_predictors = CLINICAL_PREDICTORS + IMU_PREDICTORS + [OUTCOME]
    missing = [col for col in all_predictors if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    
    X_clinical = df[CLINICAL_PREDICTORS].copy()
    X_imu = df[IMU_PREDICTORS].copy()
    y = df[OUTCOME].copy()
    
    for col in X_clinical.columns:
        if X_clinical[col].isna().any():
            X_clinical[col].fillna(X_clinical[col].median(), inplace=True)
    
    for col in X_imu.columns:
        if X_imu[col].isna().any():
            X_imu[col].fillna(X_imu[col].median(), inplace=True)
    
    mask = ~y.isna()
    X_clinical = X_clinical[mask].reset_index(drop=True)
    X_imu = X_imu[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)
    
    print(f"\n✓ Final sample: {len(y)} participants")
    print(f"  Falls: {y.sum()} ({y.mean()*100:.1f}%)")
    print(f"  Clinical features: {len(CLINICAL_PREDICTORS)}")
    print(f"  IMU features: {len(IMU_PREDICTORS)}")
    
    return X_clinical, X_imu, y


def fit_penalized_logistic(X_train, y_train, X_test, y_test):
    """Fit penalized logistic regression."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    from sklearn.linear_model import LogisticRegressionCV
    
    try:
        model = LogisticRegressionCV(
            penalty='elasticnet',
            solver='saga',
            l1_ratios=L1_RATIOS,
            cv=N_INNER_FOLDS,
            random_state=RANDOM_STATE,
            max_iter=MAX_ITER,
            scoring='roc_auc',
            n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)
    except:
        model = LogisticRegression(
            penalty='l2',
            C=1.0,
            random_state=RANDOM_STATE,
            max_iter=MAX_ITER
        )
        model.fit(X_train_scaled, y_train)
    
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    auc = roc_auc_score(y_test, y_pred_proba)
    brier = brier_score_loss(y_test, y_pred_proba)
    logloss = log_loss(y_test, y_pred_proba)
    
    return {
        'model': model,
        'scaler': scaler,
        'y_pred_proba': y_pred_proba,
        'y_pred': y_pred,
        'auc': auc,
        'brier': brier,
        'logloss': logloss
    }


# ==================================================================
# MAIN FUNCTION
# ==================================================================

def main():
    """Main analysis pipeline."""
    print("\n" + "#"*70)
    print("ENHANCED ANALYSIS WITH CONFUSION MATRICES, NRI, AND DCA")
    print("#"*70)
    print("\nNew features:")
    print("  ✅ Confusion matrices at thresholds:", RISK_THRESHOLDS)
    print("  ✅ NRI with 95% CIs (via bootstrap)")
    print("  ✅ Decision curve analysis with 95% CIs")
    print("#"*70)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    X_clinical, X_imu, y = load_data()
    
    # Run enhanced nested CV
    results = nested_cv_analysis_enhanced(X_clinical, X_imu, y)
    
    # Aggregate and bootstrap
    bootstrap_results = aggregate_and_bootstrap(results)
    
    # Create confusion matrix DataFrame
    cm_df = pd.DataFrame(results['confusion_matrices'])
    
    # Visualizations
    plot_confusion_matrices(cm_df, OUTPUT_DIR)
    plot_decision_curves(bootstrap_results['dca'], OUTPUT_DIR)
    
    # Save results
    save_detailed_results(results, bootstrap_results, cm_df, OUTPUT_DIR)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print(f"\nAll results saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  - confusion_matrices.png")
    print("  - confusion_matrices_summary.csv")
    print("  - confusion_matrices_full.csv")
    print("  - nri_results.csv")
    print("  - decision_curve_analysis.csv")
    print("  - decision_curve_analysis.png")


if __name__ == "__main__":
    main()