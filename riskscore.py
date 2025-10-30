"""
Stratified Analysis: IMU Features Within Clinical Risk Groups
=================================================================

Research Question: Do IMU features improve fall prediction within the 
high-risk group (score ≥6) identified by validated clinical risk tool?
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from scipy import stats
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ==================================================================
# CONFIGURATION
# ==================================================================
DATA_FILE = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/RAMP_master.csv")
OUTPUT_DIR = Path("/Users/bsuffoletto/Desktop/RAMP/Pipeline/risk_score_stratified")

# Clinical risk score components (map to your variable names)
RISK_SCORE_COMPONENTS = {
    'agecat': 1,              # Age 70+
    'risk_depression_any': 2,
    'risk_anemia_any': 3,
    'frid_opioids_any': 2,
    'frid_antihistamines_any': 2,
    'frid_oral_hypoglycaemics_any': 2,
    'lone': 4,                # Lives alone or with one other
    'isol': 2,                # Leaves home <1x/day
}

IMU_FEATURES = [
    'si_domfrqgy',
    'si_bnd051gy',
    'st_bnd005ac',
    'st_dur_s'
]

OUTCOME = 'anyfall'
VALIDATED_CUTOFF = 6  # Score ≥6 = high risk

# ==================================================================


def calculate_clinical_risk_score(df):
    """
    Calculate clinical risk score based on validated tool.
    """
    print("="*70)
    print("CALCULATING CLINICAL RISK SCORE")
    print("="*70)
    
    df = df.copy()
    
    # Initialize score
    df['risk_score'] = 0
    
    # Add points for each component
    for variable, points in RISK_SCORE_COMPONENTS.items():
        if variable in df.columns:
            df['risk_score'] += df[variable].fillna(0) * points
            print(f"  {variable}: {points} points")
        else:
            print(f"  ⚠ {variable} not found in data")
    
    # Handle p6fallcat (falls in past 6 months)
    # Assuming: 0=none, 1=one-two (2 points), 2=3+ (7 points)
    if 'p6fallcat' in df.columns:
        fall_points = df['p6fallcat'].map({0: 0, 1: 2, 2: 7})
        df['risk_score'] += fall_points.fillna(0)
        print(f"  p6fallcat (falls): 0/2/7 points")
    
    # Risk group classification
    df['risk_group'] = df['risk_score'].apply(
        lambda x: 'High Risk (≥6)' if x >= VALIDATED_CUTOFF else 'Low Risk (<6)'
    )
    
    print(f"\n✓ Risk Score Statistics:")
    print(f"  Mean: {df['risk_score'].mean():.1f}")
    print(f"  Median: {df['risk_score'].median():.0f}")
    print(f"  Range: {df['risk_score'].min():.0f}-{df['risk_score'].max():.0f}")
    print(f"  SD: {df['risk_score'].std():.1f}")
    
    print(f"\n✓ Risk Group Distribution:")
    print(f"  Low Risk (<6):  n={sum(df['risk_score'] < VALIDATED_CUTOFF)} "
          f"({sum(df['risk_score'] < VALIDATED_CUTOFF)/len(df)*100:.1f}%)")
    print(f"  High Risk (≥6): n={sum(df['risk_score'] >= VALIDATED_CUTOFF)} "
          f"({sum(df['risk_score'] >= VALIDATED_CUTOFF)/len(df)*100:.1f}%)")
    
    return df


def validate_risk_score(df):
    """
    Validate the clinical risk score in this cohort.
    """
    print("\n" + "="*70)
    print("VALIDATING CLINICAL RISK SCORE")
    print("="*70)
    
    # Fall rates by risk group
    fall_rate_low = df[df['risk_score'] < VALIDATED_CUTOFF][OUTCOME].mean()
    fall_rate_high = df[df['risk_score'] >= VALIDATED_CUTOFF][OUTCOME].mean()
    
    print(f"\nFall Rates by Risk Group:")
    print(f"  Low Risk (<6):  {fall_rate_low*100:.1f}%")
    print(f"  High Risk (≥6): {fall_rate_high*100:.1f}%")
    print(f"  Risk Ratio:     {fall_rate_high/fall_rate_low:.2f}")
    
    # Chi-square test
    contingency = pd.crosstab(df['risk_group'], df[OUTCOME])
    chi2, p_value, dof, expected = chi2_contingency(contingency)
    print(f"\n  Chi-square test: χ²={chi2:.2f}, p={p_value:.4f}")
    
    # AUC of risk score alone
    auc = roc_auc_score(df[OUTCOME], df['risk_score'])
    print(f"\n  AUC of clinical risk score: {auc:.3f}")
    
    # Optimal threshold using Youden Index
    fpr, tpr, thresholds = roc_curve(df[OUTCOME], df['risk_score'])
    youden = tpr - fpr
    optimal_idx = np.argmax(youden)
    optimal_threshold = thresholds[optimal_idx]
    
    print(f"\n  Youden-optimal threshold: {optimal_threshold:.1f}")
    print(f"  {'✓ Matches validated cutoff (6)' if abs(optimal_threshold - 6) < 1 else '⚠ Differs from validated cutoff (6)'}")
    
    # Distribution of scores
    print(f"\n  Score Distribution:")
    score_dist = df['risk_score'].value_counts().sort_index()
    for score, count in score_dist.items():
        pct = count/len(df)*100
        falls = df[df['risk_score'] == score][OUTCOME].sum()
        fall_rate = df[df['risk_score'] == score][OUTCOME].mean()*100 if count > 0 else 0
        bar = '█' * int(pct/2)
        print(f"    Score {score:2.0f}: {count:3} ({pct:5.1f}%) {bar} | Falls: {falls:2} ({fall_rate:5.1f}%)")
    
    return auc, optimal_threshold


def stratified_analysis(df, risk_group):
    """
    Perform logistic regression analysis within a risk group.
    """
    print(f"\n{'='*70}")
    print(f"ANALYSIS WITHIN: {risk_group}")
    print(f"{'='*70}")
    
    # Subset data
    df_subset = df[df['risk_group'] == risk_group].copy()
    
    # Get clinical predictors
    clinical_vars = list(RISK_SCORE_COMPONENTS.keys())
    if 'p6fallcat' in df.columns:
        clinical_vars.append('p6fallcat')
    
    X_clinical = df_subset[clinical_vars].copy()
    X_imu = df_subset[IMU_FEATURES].copy()
    y = df_subset[OUTCOME].copy()
    
    # Handle missing
    for col in X_clinical.columns:
        if X_clinical[col].isna().any():
            X_clinical[col].fillna(X_clinical[col].median(), inplace=True)
    
    for col in X_imu.columns:
        if X_imu[col].isna().any():
            X_imu[col].fillna(X_imu[col].median(), inplace=True)
    
    print(f"\n  Sample size: n={len(df_subset)}")
    print(f"  Fall rate: {y.mean()*100:.1f}% ({y.sum()}/{len(y)})")
    print(f"  EPV (clinical): {y.sum()/len(clinical_vars):.1f}")
    print(f"  EPV (combined): {y.sum()/(len(clinical_vars)+len(IMU_FEATURES)):.1f}")
    
    # Clinical model
    lr_clinical = LogisticRegression(max_iter=1000, random_state=42)
    lr_clinical.fit(X_clinical, y)
    pred_clinical = lr_clinical.predict_proba(X_clinical)[:, 1]
    auc_clinical = roc_auc_score(y, pred_clinical)
    
    # Combined model
    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    lr_combined = LogisticRegression(max_iter=1000, random_state=42)
    lr_combined.fit(X_combined, y)
    pred_combined = lr_combined.predict_proba(X_combined)[:, 1]
    auc_combined = roc_auc_score(y, pred_combined)
    
    # Bootstrap for AUC comparison
    n_bootstrap = 1000
    auc_diffs = []
    
    np.random.seed(42)
    for _ in range(n_bootstrap):
        indices = np.random.choice(len(y), size=len(y), replace=True)
        y_boot = y.iloc[indices]
        pred_clinical_boot = pred_clinical[indices]
        pred_combined_boot = pred_combined[indices]
        
        try:
            auc_c = roc_auc_score(y_boot, pred_clinical_boot)
            auc_co = roc_auc_score(y_boot, pred_combined_boot)
            auc_diffs.append(auc_co - auc_c)
        except:
            continue
    
    auc_diff_mean = np.mean(auc_diffs)
    auc_diff_ci = np.percentile(auc_diffs, [2.5, 97.5])
    p_value = np.sum(np.array(auc_diffs) <= 0) / len(auc_diffs)
    
    print(f"\n  Results:")
    print(f"    Clinical AUC:  {auc_clinical:.3f}")
    print(f"    Combined AUC:  {auc_combined:.3f}")
    print(f"    ΔAUC:          {auc_combined - auc_clinical:+.3f}")
    print(f"    Bootstrap ΔAUC: {auc_diff_mean:+.3f} (95% CI: [{auc_diff_ci[0]:+.3f}, {auc_diff_ci[1]:+.3f}])")
    print(f"    p-value:       {p_value:.4f}")
    
    if p_value < 0.05:
        print(f"    ✓ IMU features significantly improve prediction (p<0.05)")
    else:
        print(f"    ⚠ IMU features do NOT significantly improve prediction (p≥0.05)")
    
    # IMU feature coefficients
    print(f"\n  IMU Feature Coefficients (Combined Model):")
    for feature, coef in zip(IMU_FEATURES, lr_combined.coef_[0][-len(IMU_FEATURES):]):
        or_val = np.exp(coef)
        print(f"    {feature:20s}: OR={or_val:.3f} (β={coef:+.3f})")
    
    return {
        'risk_group': risk_group,
        'n': len(df_subset),
        'n_falls': int(y.sum()),
        'fall_rate': y.mean(),
        'auc_clinical': auc_clinical,
        'auc_combined': auc_combined,
        'auc_diff': auc_combined - auc_clinical,
        'auc_diff_boot': auc_diff_mean,
        'auc_diff_ci': auc_diff_ci,
        'p_value': p_value,
        'clinical_model': lr_clinical,
        'combined_model': lr_combined,
        'pred_clinical': pred_clinical,
        'pred_combined': pred_combined,
        'y': y
    }


def test_interaction(df):
    """
    Test whether IMU benefit differs by risk group (interaction test).
    """
    print("\n" + "="*70)
    print("INTERACTION ANALYSIS")
    print("="*70)
    print("Testing: Does IMU benefit vary by clinical risk group?")
    
    # Prepare data
    clinical_vars = list(RISK_SCORE_COMPONENTS.keys())
    if 'p6fallcat' in df.columns:
        clinical_vars.append('p6fallcat')
    
    X_clinical = df[clinical_vars].copy()
    X_imu = df[IMU_FEATURES].copy()
    y = df[OUTCOME].copy()
    
    # Handle missing
    for col in X_clinical.columns:
        if X_clinical[col].isna().any():
            X_clinical[col].fillna(X_clinical[col].median(), inplace=True)
    
    for col in X_imu.columns:
        if X_imu[col].isna().any():
            X_imu[col].fillna(X_imu[col].median(), inplace=True)
    
    # Create high-risk indicator
    df['high_risk'] = (df['risk_score'] >= VALIDATED_CUTOFF).astype(int)
    
    # Model with interaction terms
    X_combined = pd.concat([X_clinical, X_imu], axis=1)
    
    # Create interaction terms (IMU × high_risk)
    for imu_feature in IMU_FEATURES:
        interaction_name = f"{imu_feature}_x_highrisk"
        X_combined[interaction_name] = X_imu[imu_feature] * df['high_risk']
    
    # Fit model with interactions
    lr_interaction = LogisticRegression(max_iter=1000, random_state=42)
    lr_interaction.fit(X_combined, y)
    
    # Test significance of interaction terms
    print(f"\n  Interaction Terms (IMU × High Risk):")
    interaction_terms = [f"{feat}_x_highrisk" for feat in IMU_FEATURES]
    
    for term, coef in zip(interaction_terms, lr_interaction.coef_[0][-len(IMU_FEATURES):]):
        or_val = np.exp(coef)
        print(f"    {term:35s}: OR={or_val:.3f} (β={coef:+.3f})")
    
    # Compare models
    lr_no_interaction = LogisticRegression(max_iter=1000, random_state=42)
    X_no_interaction = pd.concat([X_clinical, X_imu, df[['high_risk']]], axis=1)
    lr_no_interaction.fit(X_no_interaction, y)
    
    pred_interaction = lr_interaction.predict_proba(X_combined)[:, 1]
    pred_no_interaction = lr_no_interaction.predict_proba(X_no_interaction)[:, 1]
    
    auc_interaction = roc_auc_score(y, pred_interaction)
    auc_no_interaction = roc_auc_score(y, pred_no_interaction)
    
    print(f"\n  Model Comparison:")
    print(f"    Without interactions: AUC={auc_no_interaction:.3f}")
    print(f"    With interactions:    AUC={auc_interaction:.3f}")
    print(f"    ΔAUC:                 {auc_interaction - auc_no_interaction:+.3f}")
    
    if auc_interaction - auc_no_interaction > 0.01:
        print(f"\n  ✓ Evidence of interaction (ΔAUC > 0.01)")
        print(f"    IMU benefit appears to differ by risk group")
    else:
        print(f"\n  ⚠ Little evidence of interaction (ΔAUC ≤ 0.01)")
        print(f"    IMU benefit appears consistent across risk groups")


def create_visualizations(df, results_low, results_high, output_dir):
    """
    Create comprehensive visualizations.
    """
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Risk score distribution with fall rates
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Score distribution
    ax = axes[0]
    score_dist = df.groupby('risk_score').agg({
        OUTCOME: ['count', 'sum', 'mean']
    }).reset_index()
    score_dist.columns = ['score', 'n', 'falls', 'fall_rate']
    
    colors = ['#06A77D' if s < VALIDATED_CUTOFF else '#E63946' 
             for s in score_dist['score']]
    
    ax.bar(score_dist['score'], score_dist['n'], color=colors, alpha=0.7,
           edgecolor='black', linewidth=1.5)
    ax.axvline(VALIDATED_CUTOFF - 0.5, color='black', linestyle='--', 
              linewidth=2, label=f'Validated Cutoff (≥{VALIDATED_CUTOFF})')
    ax.set_xlabel('Clinical Risk Score', fontsize=13, fontweight='bold')
    ax.set_ylabel('Number of Participants', fontsize=13, fontweight='bold')
    ax.set_title('Distribution of Clinical Risk Scores', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3, axis='y')
    
    # Fall rate by score
    ax = axes[1]
    ax.plot(score_dist['score'], score_dist['fall_rate']*100, 
           'o-', color='#2E86AB', linewidth=2.5, markersize=8)
    ax.axvline(VALIDATED_CUTOFF - 0.5, color='black', linestyle='--', 
              linewidth=2, alpha=0.7)
    ax.set_xlabel('Clinical Risk Score', fontsize=13, fontweight='bold')
    ax.set_ylabel('Fall Rate (%)', fontsize=13, fontweight='bold')
    ax.set_title('Fall Rate by Clinical Risk Score', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'risk_score_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: risk_score_distribution.png")
    
    # 2. ROC curves stratified by risk group
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, (results, title) in enumerate([
        (results_low, 'Low Risk (<6)'),
        (results_high, 'High Risk (≥6)')
    ]):
        ax = axes[idx]
        
        # Clinical ROC
        fpr_c, tpr_c, _ = roc_curve(results['y'], results['pred_clinical'])
        ax.plot(fpr_c, tpr_c, linewidth=2.5, color='#2E86AB',
               label=f"Clinical (AUC={results['auc_clinical']:.3f})")
        
        # Combined ROC
        fpr_co, tpr_co, _ = roc_curve(results['y'], results['pred_combined'])
        ax.plot(fpr_co, tpr_co, linewidth=2.5, color='#E63946',
               label=f"Combined (AUC={results['auc_combined']:.3f})")
        
        # Reference line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5)
        
        ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        ax.set_title(f'ROC Curves: {title}\n(ΔAUC={results["auc_diff"]:+.3f}, p={results["p_value"]:.3f})', 
                    fontsize=13, fontweight='bold')
        ax.legend(fontsize=11, loc='lower right')
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'roc_curves_stratified.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: roc_curves_stratified.png")
    
    # 3. Comparison of IMU benefit
    fig, ax = plt.subplots(figsize=(10, 6))
    
    groups = ['Low Risk\n(<6)', 'High Risk\n(≥6)']
    auc_diffs = [results_low['auc_diff_boot'], results_high['auc_diff_boot']]
    ci_lowers = [results_low['auc_diff_ci'][0], results_high['auc_diff_ci'][0]]
    ci_uppers = [results_low['auc_diff_ci'][1], results_high['auc_diff_ci'][1]]
    p_values = [results_low['p_value'], results_high['p_value']]
    
    colors = ['#2E86AB', '#E63946']
    x_pos = np.arange(len(groups))
    
    ax.bar(x_pos, auc_diffs, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax.errorbar(x_pos, auc_diffs, 
               yerr=[np.array(auc_diffs) - np.array(ci_lowers),
                     np.array(ci_uppers) - np.array(auc_diffs)],
               fmt='none', color='black', capsize=10, linewidth=2)
    
    ax.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(groups, fontsize=12, fontweight='bold')
    ax.set_ylabel('ΔAUC (Combined - Clinical)', fontsize=13, fontweight='bold')
    ax.set_title('IMU Feature Benefit by Clinical Risk Group', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    
    # Add p-values
    for i, (pos, p) in enumerate(zip(x_pos, p_values)):
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        ax.text(pos, auc_diffs[i] + (ci_uppers[i] - auc_diffs[i]) + 0.01,
               f'p={p:.3f}\n{sig}', ha='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'imu_benefit_by_risk_group.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: imu_benefit_by_risk_group.png")


def create_summary_table(df, results_low, results_high, output_dir):
    """
    Create comprehensive summary table.
    """
    summary = pd.DataFrame({
        'Risk_Group': ['Low Risk (<6)', 'High Risk (≥6)', 'Overall'],
        'N': [
            results_low['n'],
            results_high['n'],
            len(df)
        ],
        'Falls_n': [
            results_low['n_falls'],
            results_high['n_falls'],
            int(df[OUTCOME].sum())
        ],
        'Fall_Rate_%': [
            results_low['fall_rate'] * 100,
            results_high['fall_rate'] * 100,
            df[OUTCOME].mean() * 100
        ],
        'Clinical_AUC': [
            results_low['auc_clinical'],
            results_high['auc_clinical'],
            np.nan
        ],
        'Combined_AUC': [
            results_low['auc_combined'],
            results_high['auc_combined'],
            np.nan
        ],
        'Delta_AUC': [
            results_low['auc_diff_boot'],
            results_high['auc_diff_boot'],
            np.nan
        ],
        'Delta_AUC_95CI': [
            f"[{results_low['auc_diff_ci'][0]:+.3f}, {results_low['auc_diff_ci'][1]:+.3f}]",
            f"[{results_high['auc_diff_ci'][0]:+.3f}, {results_high['auc_diff_ci'][1]:+.3f}]",
            '-'
        ],
        'p_value': [
            results_low['p_value'],
            results_high['p_value'],
            np.nan
        ],
        'Significant': [
            'Yes' if results_low['p_value'] < 0.05 else 'No',
            'Yes' if results_high['p_value'] < 0.05 else 'No',
            '-'
        ]
    })
    
    summary.to_csv(output_dir / 'stratified_analysis_summary.csv', index=False)
    print("\n✓ Saved: stratified_analysis_summary.csv")
    
    print("\n" + "="*70)
    print("STRATIFIED ANALYSIS SUMMARY TABLE")
    print("="*70)
    print(summary.to_string(index=False))
    
    return summary


def main():
    """
    Main analysis pipeline for risk-stratified evaluation.
    """
    print("\n" + "#"*70)
    print("RISK-STRATIFIED ANALYSIS: IMU FEATURES WITHIN VALIDATED RISK GROUPS")
    print("#"*70)
    print(f"Validated clinical risk tool cutoff: Score ≥{VALIDATED_CUTOFF}")
    print("#"*70)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    df = pd.read_csv(DATA_FILE)
    print(f"\nLoaded: {len(df)} participants")
    
    # Calculate risk scores
    df = calculate_clinical_risk_score(df)
    
    # Validate risk score
    score_auc, optimal_cutoff = validate_risk_score(df)
    
    # Stratified analyses
    results_low = stratified_analysis(df, 'Low Risk (<6)')
    results_high = stratified_analysis(df, 'High Risk (≥6)')
    
    # Interaction test
    test_interaction(df)
    
    # Create visualizations
    create_visualizations(df, results_low, results_high, OUTPUT_DIR)
    
    # Summary table
    summary = create_summary_table(df, results_low, results_high, OUTPUT_DIR)
    
    # Final interpretation
    print("\n" + "="*70)
    print("KEY FINDINGS & CLINICAL IMPLICATIONS")
    print("="*70)
    
    print(f"\n1. Clinical Risk Score Validation:")
    print(f"   Score ≥{VALIDATED_CUTOFF} identifies high-risk individuals:")
    print(f"   - Fall rate: {results_high['fall_rate']*100:.1f}% (high-risk) vs "
          f"{results_low['fall_rate']*100:.1f}% (low-risk)")
    print(f"   - AUC of score alone: {score_auc:.3f}")
    print(f"   {'✓ Validated cutoff confirmed in this cohort' if abs(optimal_cutoff - VALIDATED_CUTOFF) < 1 else '⚠ Optimal differs slightly'}")
    
    print(f"\n2. IMU Features in LOW RISK Group (Score <{VALIDATED_CUTOFF}):")
    print(f"   ΔAUC: {results_low['auc_diff_boot']:+.3f} "
          f"(95% CI: [{results_low['auc_diff_ci'][0]:+.3f}, {results_low['auc_diff_ci'][1]:+.3f}])")
    print(f"   p-value: {results_low['p_value']:.4f}")
    print(f"   {'✓ Significant improvement' if results_low['p_value'] < 0.05 else '⚠ NOT significant'}")
    
    print(f"\n3. IMU Features in HIGH RISK Group (Score ≥{VALIDATED_CUTOFF}):")
    print(f"   ΔAUC: {results_high['auc_diff_boot']:+.3f} "
          f"(95% CI: [{results_high['auc_diff_ci'][0]:+.3f}, {results_high['auc_diff_ci'][1]:+.3f}])")
    print(f"   p-value: {results_high['p_value']:.4f}")
    print(f"   {'✓ Significant improvement' if results_high['p_value'] < 0.05 else '⚠ NOT significant'}")
    
    print(f"\n4. Clinical Implementation Pathway:")
    if results_high['p_value'] < 0.05 and results_low['p_value'] >= 0.05:
        print(f"   ✓ IMU features provide value ONLY in high-risk group")
        print(f"   Recommendation:")
        print(f"   - Step 1: Screen all patients with clinical risk score")
        print(f"   - Step 2: If score ≥{VALIDATED_CUTOFF}, perform IMU-based gait assessment")
        print(f"   - Step 3: Use combined model for risk stratification in high-risk group")
    elif results_high['p_value'] < 0.05 and results_low['p_value'] < 0.05:
        print(f"   ✓ IMU features provide value in BOTH groups")
        print(f"   Recommendation: IMU assessment may benefit all patients")
    elif results_high['p_value'] >= 0.05 and results_low['p_value'] >= 0.05:
        print(f"   ⚠ IMU features provide limited additional value")
        print(f"   Clinical risk score alone may be sufficient")
    else:
        print(f"   ⚠ IMU features provide value ONLY in low-risk group")
        print(f"   This is unexpected - may indicate complementary information")
    
    print(f"\n✓ All results saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  • stratified_analysis_summary.csv")
    print("  • risk_score_distribution.png")
    print("  • roc_curves_stratified.png")
    print("  • imu_benefit_by_risk_group.png")


if __name__ == "__main__":
    main()