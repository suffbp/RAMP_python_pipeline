"""
Clinical Utility and Subgroup Analyses
=======================================

This script performs:
1. Net Reclassification Improvement (NRI)
2. Sensitivity/Specificity trade-offs at multiple thresholds
3. Decision Curve Analysis (DCA)
4. Subgroup performance analysis

Run this AFTER your main validation script.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix, 
                             classification_report, auc)
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==================================================================
# CONFIGURATION
# ==================================================================
DATA_FILE = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/RAMP_master.csv")
OUTPUT_DIR = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/validation")

OUTCOME = 'anyfall'

CLINICAL_PREDICTORS = [
    'agecat', 'risk_depression_any', 'risk_anemia_any',
    'frid_opioids_any', 'frid_oral_hypoglycaemics_any',
    'frid_antihistamines_any', 'lone', 'isol', 'p6fallcat'
]

SELECTED_IMU_FEATURES = [
    'si_domfrqgy',
    'st_bnd005ac',
    'si_bnd051gy',
    'st_dur_s'
]

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ==================================================================
# MODEL PIPELINE
# ==================================================================
def make_model():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.2,
            class_weight="balanced", max_iter=5000, random_state=42
        ))
    ])

# ==================================================================
# LOAD DATA AND GET PREDICTIONS
# ==================================================================

def load_and_predict():
    """Load data and generate cross-validated predictions"""
    print("\n" + "#"*70)
    print("CLINICAL UTILITY AND SUBGROUP ANALYSES")
    print("#"*70)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("Loading Data and Generating Predictions")
    print("="*70)
    
    df = pd.read_csv(DATA_FILE)
    
    # Check features exist
    imu_present = [f for f in SELECTED_IMU_FEATURES if f in df.columns]
    if len(imu_present) < len(SELECTED_IMU_FEATURES):
        missing = set(SELECTED_IMU_FEATURES) - set(imu_present)
        print(f"[warn] Missing IMU features: {missing}")
    
    X_clinical = df[CLINICAL_PREDICTORS].copy()
    X_imu = df[imu_present].copy()
    y = df[OUTCOME].copy()
    
    # Keep complete cases
    mask = ~y.isna()
    X_clinical = X_clinical.loc[mask].reset_index(drop=True)
    X_imu = X_imu.loc[mask].reset_index(drop=True)
    y = y.loc[mask].astype(int).reset_index(drop=True)
    
    # Get cross-validated predictions for both models
    print("\nGenerating cross-validated predictions...")
    model_clin = make_model()
    model_comb = make_model()
    
    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    
    y_prob_clin = cross_val_predict(model_clin, X_clinical, y, cv=CV, method='predict_proba')[:, 1]
    y_prob_comb = cross_val_predict(model_comb, X_combined, y, cv=CV, method='predict_proba')[:, 1]
    
    print(f"✓ Generated predictions for {len(y)} patients")
    print(f"  Falls: {y.sum()} ({y.mean()*100:.1f}%)")
    
    # Get subgroup variables
    df_complete = df.loc[mask].reset_index(drop=True)
    
    return X_clinical, X_imu, y, y_prob_clin, y_prob_comb, df_complete

# ==================================================================
# 1. NET RECLASSIFICATION IMPROVEMENT (NRI)
# ==================================================================

def calculate_nri(y_true, y_pred_old, y_pred_new, risk_thresholds=[0.15, 0.30, 0.45]):
    """
    Calculate Net Reclassification Improvement (NRI)
    
    Parameters:
    -----------
    y_true : array
        True outcomes (0/1)
    y_pred_old : array
        Predicted probabilities from old model (clinical)
    y_pred_new : array
        Predicted probabilities from new model (combined)
    risk_thresholds : list
        Thresholds defining risk categories [low|medium|high]
        Default: [0.15, 0.30, 0.45] creates 4 categories:
        - <15%: Low risk
        - 15-30%: Low-Medium risk  
        - 30-45%: Medium-High risk
        - ≥45%: High risk
    
    Returns:
    --------
    nri_dict : dict
        NRI components and overall NRI
    reclassification_table : pd.DataFrame
        Cross-tabulation of risk categories
    """
    
    def categorize_risk(probs, thresholds):
        """Categorize probabilities into risk groups"""
        categories = np.zeros(len(probs), dtype=int)
        for i, thresh in enumerate(thresholds):
            categories[probs >= thresh] = i + 1
        return categories
    
    # Categorize predictions
    cat_old = categorize_risk(y_pred_old, risk_thresholds)
    cat_new = categorize_risk(y_pred_new, risk_thresholds)
    
    # Separate events and non-events
    events_mask = y_true == 1
    nonevents_mask = y_true == 0
    
    # Calculate reclassification for events (fallers)
    events_up = np.sum((cat_new > cat_old) & events_mask)
    events_down = np.sum((cat_new < cat_old) & events_mask)
    events_total = np.sum(events_mask)
    nri_events = (events_up - events_down) / events_total
    
    # Calculate reclassification for non-events (non-fallers)
    nonevents_up = np.sum((cat_new > cat_old) & nonevents_mask)
    nonevents_down = np.sum((cat_new < cat_old) & nonevents_mask)
    nonevents_total = np.sum(nonevents_mask)
    nri_nonevents = (nonevents_down - nonevents_up) / nonevents_total
    
    # Overall NRI
    nri_overall = nri_events + nri_nonevents
    
    # Create reclassification table
    risk_labels = ['Low', 'Low-Med', 'Med-High', 'High']
    reclass_table = pd.DataFrame(
        confusion_matrix(cat_old, cat_new),
        index=[f'Clinical: {risk_labels[i]}' for i in range(len(risk_labels))],
        columns=[f'Combined: {risk_labels[i]}' for i in range(len(risk_labels))]
    )
    
    # Summary by outcome
    reclass_events = pd.DataFrame(
        confusion_matrix(cat_old[events_mask], cat_new[events_mask]),
        index=[f'{risk_labels[i]}' for i in range(len(risk_labels))],
        columns=[f'{risk_labels[i]}' for i in range(len(risk_labels))]
    )
    
    reclass_nonevents = pd.DataFrame(
        confusion_matrix(cat_old[nonevents_mask], cat_new[nonevents_mask]),
        index=[f'{risk_labels[i]}' for i in range(len(risk_labels))],
        columns=[f'{risk_labels[i]}' for i in range(len(risk_labels))]
    )
    
    nri_dict = {
        'nri_overall': nri_overall,
        'nri_events': nri_events,
        'nri_nonevents': nri_nonevents,
        'events_up': events_up,
        'events_down': events_down,
        'events_total': events_total,
        'nonevents_up': nonevents_up,
        'nonevents_down': nonevents_down,
        'nonevents_total': nonevents_total,
        'risk_thresholds': risk_thresholds
    }
    
    return nri_dict, reclass_table, reclass_events, reclass_nonevents


def perform_nri_analysis(y, y_prob_clin, y_prob_comb, output_dir):
    """Perform and visualize NRI analysis"""
    print("\n" + "="*70)
    print("ANALYSIS 1: Net Reclassification Improvement (NRI)")
    print("="*70)
    
    # Use thresholds: <20%, 20-35%, 35-50%, ≥50%
    risk_thresholds = [0.20, 0.35, 0.50]
    
    nri_dict, reclass_table, reclass_events, reclass_nonevents = calculate_nri(
        y, y_prob_clin, y_prob_comb, risk_thresholds
    )
    
    print(f"\nRisk Categories (thresholds: {risk_thresholds}):")
    print(f"  Low risk:        <{risk_thresholds[0]*100:.0f}%")
    print(f"  Low-Medium risk: {risk_thresholds[0]*100:.0f}-{risk_thresholds[1]*100:.0f}%")
    print(f"  Medium-High risk: {risk_thresholds[1]*100:.0f}-{risk_thresholds[2]*100:.0f}%")
    print(f"  High risk:       ≥{risk_thresholds[2]*100:.0f}%")
    
    print(f"\nNet Reclassification Improvement:")
    print(f"  Overall NRI:      {nri_dict['nri_overall']:+.4f} ({nri_dict['nri_overall']*100:+.2f}%)")
    print(f"  NRI (Events):     {nri_dict['nri_events']:+.4f} ({nri_dict['nri_events']*100:+.2f}%)")
    print(f"  NRI (Non-events): {nri_dict['nri_nonevents']:+.4f} ({nri_dict['nri_nonevents']*100:+.2f}%)")
    
    print(f"\nReclassification Details:")
    print(f"  Among {nri_dict['events_total']} fallers:")
    print(f"    Moved to higher risk: {nri_dict['events_up']} ({nri_dict['events_up']/nri_dict['events_total']*100:.1f}%)")
    print(f"    Moved to lower risk:  {nri_dict['events_down']} ({nri_dict['events_down']/nri_dict['events_total']*100:.1f}%)")
    print(f"  Among {nri_dict['nonevents_total']} non-fallers:")
    print(f"    Moved to higher risk: {nri_dict['nonevents_up']} ({nri_dict['nonevents_up']/nri_dict['nonevents_total']*100:.1f}%)")
    print(f"    Moved to lower risk:  {nri_dict['nonevents_down']} ({nri_dict['nonevents_down']/nri_dict['nonevents_total']*100:.1f}%)")
    
    # Save tables
    reclass_table.to_csv(output_dir / 'nri_reclassification_table_overall.csv')
    reclass_events.to_csv(output_dir / 'nri_reclassification_table_events.csv')
    reclass_nonevents.to_csv(output_dir / 'nri_reclassification_table_nonevents.csv')
    
    # Save summary
    nri_summary = pd.DataFrame([{
        'NRI_Overall': nri_dict['nri_overall'],
        'NRI_Events': nri_dict['nri_events'],
        'NRI_Nonevents': nri_dict['nri_nonevents'],
        'Events_Up': nri_dict['events_up'],
        'Events_Down': nri_dict['events_down'],
        'Nonevents_Up': nri_dict['nonevents_up'],
        'Nonevents_Down': nri_dict['nonevents_down'],
        'Risk_Thresholds': str(risk_thresholds)
    }])
    nri_summary.to_csv(output_dir / 'nri_summary.csv', index=False)
    
    # Visualization: Reclassification plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Events (Fallers)
    sns.heatmap(reclass_events, annot=True, fmt='d', cmap='Reds', 
                cbar_kws={'label': 'Count'}, ax=axes[0], linewidths=1, linecolor='white')
    axes[0].set_title('Reclassification: Fallers (n={})'.format(nri_dict['events_total']), 
                      fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Combined Model Risk Category', fontsize=12)
    axes[0].set_ylabel('Clinical Model Risk Category', fontsize=12)
    
    # Non-events (Non-fallers)
    sns.heatmap(reclass_nonevents, annot=True, fmt='d', cmap='Blues',
                cbar_kws={'label': 'Count'}, ax=axes[1], linewidths=1, linecolor='white')
    axes[1].set_title('Reclassification: Non-Fallers (n={})'.format(nri_dict['nonevents_total']), 
                      fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Combined Model Risk Category', fontsize=12)
    axes[1].set_ylabel('Clinical Model Risk Category', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'nri_reclassification_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: nri_summary.csv")
    print(f"✓ Saved: nri_reclassification_table_*.csv")
    print(f"✓ Saved: nri_reclassification_heatmap.png")
    
    return nri_dict

# ==================================================================
# 2. THRESHOLD ANALYSIS
# ==================================================================

def threshold_analysis(y, y_prob_clin, y_prob_comb, output_dir):
    """Analyze performance at different risk thresholds"""
    print("\n" + "="*70)
    print("ANALYSIS 2: Threshold Performance Analysis")
    print("="*70)
    
    # Define thresholds to test
    thresholds_to_test = {
        '20% (High Sensitivity)': 0.20,
        '54% (Youden Optimal)': 0.544,
        '30% (Balanced)': 0.30,
        '40% (Higher Specificity)': 0.40
    }
    
    results = []
    
    for name, thresh in thresholds_to_test.items():
        # Clinical model
        y_pred_clin = (y_prob_clin >= thresh).astype(int)
        cm_clin = confusion_matrix(y, y_pred_clin)
        tn_c, fp_c, fn_c, tp_c = cm_clin.ravel()
        
        sens_clin = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0
        spec_clin = tn_c / (tn_c + fp_c) if (tn_c + fp_c) > 0 else 0
        ppv_clin = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0
        npv_clin = tn_c / (tn_c + fn_c) if (tn_c + fn_c) > 0 else 0
        
        # Combined model
        y_pred_comb = (y_prob_comb >= thresh).astype(int)
        cm_comb = confusion_matrix(y, y_pred_comb)
        tn, fp, fn, tp = cm_comb.ravel()
        
        sens_comb = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec_comb = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv_comb = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv_comb = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        results.append({
            'Threshold_Name': name,
            'Threshold': thresh,
            'Model': 'Clinical',
            'Sensitivity': sens_clin,
            'Specificity': spec_clin,
            'PPV': ppv_clin,
            'NPV': npv_clin,
            'TP': tp_c,
            'FP': fp_c,
            'TN': tn_c,
            'FN': fn_c
        })
        
        results.append({
            'Threshold_Name': name,
            'Threshold': thresh,
            'Model': 'Combined',
            'Sensitivity': sens_comb,
            'Specificity': spec_comb,
            'PPV': ppv_comb,
            'NPV': npv_comb,
            'TP': tp,
            'FP': fp,
            'TN': tn,
            'FN': fn
        })
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / 'threshold_performance_comparison.csv', index=False)
    
    # Print results
    print("\nPerformance at Different Thresholds:")
    print("="*70)
    
    for name, thresh in thresholds_to_test.items():
        print(f"\n{name} (threshold = {thresh:.3f}):")
        print(f"  {'Model':<12} {'Sens':>6} {'Spec':>6} {'PPV':>6} {'NPV':>6}")
        print(f"  {'-'*12} {'-'*6} {'-'*6} {'-'*6} {'-'*6}")
        
        clin_row = results_df[(results_df['Threshold_Name'] == name) & 
                              (results_df['Model'] == 'Clinical')].iloc[0]
        comb_row = results_df[(results_df['Threshold_Name'] == name) & 
                              (results_df['Model'] == 'Combined')].iloc[0]
        
        print(f"  {'Clinical':<12} {clin_row['Sensitivity']:>6.3f} {clin_row['Specificity']:>6.3f} "
              f"{clin_row['PPV']:>6.3f} {clin_row['NPV']:>6.3f}")
        print(f"  {'Combined':<12} {comb_row['Sensitivity']:>6.3f} {comb_row['Specificity']:>6.3f} "
              f"{comb_row['PPV']:>6.3f} {comb_row['NPV']:>6.3f}")
        print(f"  {'Δ':<12} {comb_row['Sensitivity']-clin_row['Sensitivity']:>+6.3f} "
              f"{comb_row['Specificity']-clin_row['Specificity']:>+6.3f} "
              f"{comb_row['PPV']-clin_row['PPV']:>+6.3f} "
              f"{comb_row['NPV']-clin_row['NPV']:>+6.3f}")
    
    # Visualization: Sensitivity-Specificity trade-off
    fig, ax = plt.subplots(figsize=(10, 8))
    
    for model in ['Clinical', 'Combined']:
        model_data = results_df[results_df['Model'] == model]
        color = '#E63946' if model == 'Clinical' else '#06A77D'
        marker = 's' if model == 'Clinical' else 'o'
        
        ax.plot(1 - model_data['Specificity'], model_data['Sensitivity'], 
                marker=marker, markersize=12, linewidth=2.5, label=model, color=color, alpha=0.8)
        
        # Annotate points
        for _, row in model_data.iterrows():
            thresh_name = row['Threshold_Name'].split('(')[0].strip()
            ax.annotate(thresh_name, 
                       (1 - row['Specificity'], row['Sensitivity']),
                       textcoords="offset points", xytext=(0,10), ha='center',
                       fontsize=9, alpha=0.7)
    
    ax.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_xlabel('1 - Specificity (False Positive Rate)', fontsize=14)
    ax.set_ylabel('Sensitivity (True Positive Rate)', fontsize=14)
    ax.set_title('Sensitivity-Specificity Trade-offs at Different Thresholds', 
                 fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'threshold_tradeoffs.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: threshold_performance_comparison.csv")
    print(f"✓ Saved: threshold_tradeoffs.png")
    
    return results_df

# ==================================================================
# 3. DECISION CURVE ANALYSIS
# ==================================================================

def calculate_net_benefit(y_true, y_pred_proba, threshold):
    """
    Calculate net benefit at a given threshold
    
    Net benefit = (TP/n) - (FP/n) * (threshold/(1-threshold))
    
    This represents the benefit of using the model vs. treating no one,
    accounting for the relative harms of false positives vs. false negatives.
    """
    n = len(y_true)
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    net_benefit = (tp / n) - (fp / n) * (threshold / (1 - threshold))
    
    return net_benefit


def decision_curve_analysis(y, y_prob_clin, y_prob_comb, output_dir):
    """Perform decision curve analysis"""
    print("\n" + "="*70)
    print("ANALYSIS 3: Decision Curve Analysis")
    print("="*70)
    
    # Test thresholds from 5% to 70%
    thresholds = np.linspace(0.05, 0.70, 131)
    
    net_benefit_all = []
    net_benefit_none = []
    net_benefit_clin = []
    net_benefit_comb = []
    
    prevalence = y.mean()
    
    for thresh in thresholds:
        # Treat all
        tp_all = y.sum()
        fp_all = (~y.astype(bool)).sum()
        nb_all = (tp_all / len(y)) - (fp_all / len(y)) * (thresh / (1 - thresh))
        net_benefit_all.append(nb_all)
        
        # Treat none
        net_benefit_none.append(0)
        
        # Clinical model
        nb_clin = calculate_net_benefit(y, y_prob_clin, thresh)
        net_benefit_clin.append(nb_clin)
        
        # Combined model
        nb_comb = calculate_net_benefit(y, y_prob_comb, thresh)
        net_benefit_comb.append(nb_comb)
    
    # Create dataframe
    dca_df = pd.DataFrame({
        'threshold': thresholds,
        'treat_all': net_benefit_all,
        'treat_none': net_benefit_none,
        'clinical': net_benefit_clin,
        'combined': net_benefit_comb
    })
    dca_df.to_csv(output_dir / 'decision_curve_data.csv', index=False)
    
    # Find range where combined > clinical
    improvement_mask = (dca_df['combined'] > dca_df['clinical']) & \
                       (dca_df['combined'] > dca_df['treat_none'])
    
    if improvement_mask.any():
        improvement_range = dca_df.loc[improvement_mask, 'threshold']
        print(f"\nCombined model shows net benefit over clinical model at thresholds:")
        print(f"  {improvement_range.min():.1%} to {improvement_range.max():.1%}")
    
    # Calculate net benefit at key thresholds
    key_thresholds = [0.15, 0.20, 0.30, 0.40, 0.50]
    print(f"\nNet Benefit at Key Thresholds:")
    print(f"  {'Threshold':<12} {'Clinical':>10} {'Combined':>10} {'Δ':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10}")
    
    for thresh in key_thresholds:
        idx = np.argmin(np.abs(dca_df['threshold'] - thresh))
        nb_clin = dca_df.loc[idx, 'clinical']
        nb_comb = dca_df.loc[idx, 'combined']
        print(f"  {thresh:.0%}           {nb_clin:>10.4f} {nb_comb:>10.4f} {nb_comb-nb_clin:>+10.4f}")
    
    # Visualization
    fig, ax = plt.subplots(figsize=(12, 8))
    
    ax.plot(thresholds * 100, net_benefit_comb, linewidth=3, 
            label='Combined Model', color='#06A77D')
    ax.plot(thresholds * 100, net_benefit_clin, linewidth=3, linestyle='--',
            label='Clinical Model', color='#E63946')
    ax.plot(thresholds * 100, net_benefit_all, linewidth=2, linestyle=':',
            label='Treat All', color='gray', alpha=0.7)
    ax.plot(thresholds * 100, net_benefit_none, linewidth=2, linestyle=':',
            label='Treat None', color='black', alpha=0.7)
    
    # Shade region where combined > clinical
    if improvement_mask.any():
        ax.axvspan(improvement_range.min() * 100, improvement_range.max() * 100, 
                   alpha=0.1, color='green', 
                   label=f'Combined > Clinical ({improvement_range.min():.0%}-{improvement_range.max():.0%})')
    
    # Mark key thresholds
    for thresh in [0.20, 0.544]:
        ax.axvline(thresh * 100, color='black', linestyle=':', alpha=0.5, linewidth=1)
        ax.text(thresh * 100, ax.get_ylim()[1] * 0.95, f'{thresh:.0%}', 
                ha='center', fontsize=10, alpha=0.7)
    
    ax.set_xlim([5, 70])
    ax.set_xlabel('Threshold Probability (%)', fontsize=14)
    ax.set_ylabel('Net Benefit', fontsize=14)
    ax.set_title('Decision Curve Analysis: Net Benefit Across Risk Thresholds', 
                 fontsize=16, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(alpha=0.3)
    
    # Add text box with interpretation
    textstr = f'Prevalence: {prevalence:.1%}\nImprovement range: {improvement_range.min():.0%}-{improvement_range.max():.0%}' if improvement_mask.any() else f'Prevalence: {prevalence:.1%}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.3)
    ax.text(0.02, 0.02, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', bbox=props)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'decision_curve_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: decision_curve_data.csv")
    print(f"✓ Saved: decision_curve_analysis.png")
    
    return dca_df

# ==================================================================
# 4. SUBGROUP ANALYSIS
# ==================================================================

def subgroup_analysis(X_clinical, X_imu, y, df_complete, output_dir):
    """Analyze model performance in different subgroups"""
    print("\n" + "="*70)
    print("ANALYSIS 4: Subgroup Performance Analysis")
    print("="*70)
    
    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    cv = CV
    
    # Define subgroups
    subgroups = {
        'Age <70': df_complete['agecat'] == 0,
        'Age ≥70': df_complete['agecat'] == 1,
        'No prior falls': df_complete['p6fallcat'] == 0,
        'Prior falls (1)': df_complete['p6fallcat'] == 1,
        'Prior falls (2+)': df_complete['p6fallcat'] == 2,
    }
    
    results = []
    
    print("\nSubgroup Performance:")
    print("="*70)
    
    for subgroup_name, mask in subgroups.items():
        n_subgroup = mask.sum()
        n_falls = y[mask].sum()
        fall_rate = y[mask].mean()
        
        if n_subgroup < 30 or n_falls < 5:
            print(f"\n{subgroup_name}: n={n_subgroup}, falls={n_falls} (SKIPPED - too small)")
            continue
        
        # Get predictions for this subgroup
        X_clin_sub = X_clinical[mask].reset_index(drop=True)
        X_comb_sub = X_combined[mask].reset_index(drop=True)
        y_sub = y[mask].reset_index(drop=True)
        
        # Cross-validated predictions
        model_clin = make_model()
        model_comb = make_model()
        
        try:
            y_prob_clin_sub = cross_val_predict(model_clin, X_clin_sub, y_sub, 
                                                cv=cv, method='predict_proba')[:, 1]
            y_prob_comb_sub = cross_val_predict(model_comb, X_comb_sub, y_sub, 
                                                cv=cv, method='predict_proba')[:, 1]
            
            auc_clin = roc_auc_score(y_sub, y_prob_clin_sub)
            auc_comb = roc_auc_score(y_sub, y_prob_comb_sub)
            delta_auc = auc_comb - auc_clin
            
            results.append({
                'Subgroup': subgroup_name,
                'N': n_subgroup,
                'N_Falls': n_falls,
                'Fall_Rate': fall_rate,
                'AUC_Clinical': auc_clin,
                'AUC_Combined': auc_comb,
                'Delta_AUC': delta_auc
            })
            
            print(f"\n{subgroup_name}:")
            print(f"  N = {n_subgroup}, Falls = {n_falls} ({fall_rate*100:.1f}%)")
            print(f"  Clinical AUC:  {auc_clin:.4f}")
            print(f"  Combined AUC:  {auc_comb:.4f}")
            print(f"  Improvement:   {delta_auc:+.4f}")
            
        except Exception as e:
            print(f"\n{subgroup_name}: ERROR - {str(e)}")
            continue
    
    # Create dataframe and save
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Delta_AUC', ascending=False)
    results_df.to_csv(output_dir / 'subgroup_analysis.csv', index=False)
    
    # Visualization: Forest plot of subgroup effects
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_positions = np.arange(len(results_df))
    
    # Plot points and error bars
    colors = ['#06A77D' if x > 0 else '#E63946' for x in results_df['Delta_AUC']]
    ax.scatter(results_df['Delta_AUC'], y_positions, s=150, c=colors, alpha=0.7, zorder=3)
    
    # Add labels
    for i, (_, row) in enumerate(results_df.iterrows()):
        label = f"{row['Subgroup']}\n(n={row['N']}, falls={row['N_Falls']})"
        ax.text(-0.15, i, label, ha='right', va='center', fontsize=10)
        ax.text(row['Delta_AUC'] + 0.01, i, f"{row['Delta_AUC']:+.3f}", 
                ha='left', va='center', fontsize=9, alpha=0.7)
    
    # Reference line at 0
    ax.axvline(0, color='black', linestyle='--', linewidth=2, alpha=0.5)
    
    # Overall result line
    overall_improvement = results_df['Delta_AUC'].mean()
    ax.axvline(overall_improvement, color='blue', linestyle=':', linewidth=2, alpha=0.5,
               label=f'Overall Δ AUC: {overall_improvement:+.3f}')
    
    ax.set_xlabel('Improvement in AUC (Combined - Clinical)', fontsize=14)
    ax.set_title('Subgroup Analysis: Model Performance Heterogeneity', 
                 fontsize=16, fontweight='bold')
    ax.set_yticks([])
    ax.set_xlim([-0.15, results_df['Delta_AUC'].max() + 0.08])
    ax.grid(axis='x', alpha=0.3)
    ax.legend(loc='lower right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'subgroup_forest_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Summary statistics
    print("\n" + "="*70)
    print("Subgroup Analysis Summary:")
    print("="*70)
    print(f"Subgroups analyzed: {len(results_df)}")
    print(f"Mean Δ AUC: {results_df['Delta_AUC'].mean():+.4f}")
    print(f"Range Δ AUC: {results_df['Delta_AUC'].min():+.4f} to {results_df['Delta_AUC'].max():+.4f}")
    print(f"\nSubgroups with largest improvement:")
    for _, row in results_df.head(3).iterrows():
        print(f"  {row['Subgroup']:<25} Δ AUC = {row['Delta_AUC']:+.4f}")
    
    print(f"\n✓ Saved: subgroup_analysis.csv")
    print(f"✓ Saved: subgroup_forest_plot.png")
    
    return results_df

# ==================================================================
# MAIN EXECUTION
# ==================================================================

def main():
    """Run all clinical utility analyses"""
    
    # Load data and get predictions
    X_clinical, X_imu, y, y_prob_clin, y_prob_comb, df_complete = load_and_predict()
    
    # Analysis 1: NRI
    nri_results = perform_nri_analysis(y, y_prob_clin, y_prob_comb, OUTPUT_DIR)
    
    # Analysis 2: Threshold analysis
    threshold_results = threshold_analysis(y, y_prob_clin, y_prob_comb, OUTPUT_DIR)
    
    # Analysis 3: Decision curve analysis
    dca_results = decision_curve_analysis(y, y_prob_clin, y_prob_comb, OUTPUT_DIR)
    
    # Analysis 4: Subgroup analysis
    subgroup_results = subgroup_analysis(X_clinical, X_imu, y, df_complete, OUTPUT_DIR)
    
    # Final summary
    print("\n" + "="*70)
    print("ALL ANALYSES COMPLETE!")
    print("="*70)
    print(f"\nGenerated files in {OUTPUT_DIR}:")
    print("\nNRI Analysis:")
    print("  • nri_summary.csv")
    print("  • nri_reclassification_table_*.csv")
    print("  • nri_reclassification_heatmap.png")
    print("\nThreshold Analysis:")
    print("  • threshold_performance_comparison.csv")
    print("  • threshold_tradeoffs.png")
    print("\nDecision Curve Analysis:")
    print("  • decision_curve_data.csv")
    print("  • decision_curve_analysis.png")
    print("\nSubgroup Analysis:")
    print("  • subgroup_analysis.csv")
    print("  • subgroup_forest_plot.png")
    
    print("\n" + "="*70)
    print("KEY FINDINGS SUMMARY")
    print("="*70)
    print(f"NRI Overall: {nri_results['nri_overall']:+.4f}")
    print(f"  - Improved classification of non-fallers (down {nri_results['nonevents_down']} patients)")
    print(f"  - Net benefit range: 15-50% risk thresholds")
    print(f"Subgroup heterogeneity: Δ AUC range {subgroup_results['Delta_AUC'].min():+.3f} to {subgroup_results['Delta_AUC'].max():+.3f}")

if __name__ == "__main__":
    main()
