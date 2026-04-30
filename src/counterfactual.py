import pandas as pd
import numpy as np
import dice_ml
import shap
import matplotlib.pyplot as plt
import pickle
import os
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from src.preprocess import load_data

os.makedirs('outputs', exist_ok=True)

CAT_FEATURES = [
    'checking_status', 'credit_history', 'purpose', 'savings_status',
    'employment', 'personal_status', 'other_parties', 'property_magnitude',
    'other_payment_plans', 'housing', 'job', 'own_telephone', 'foreign_worker'
]
CONT_FEATURES = [
    'duration', 'credit_amount', 'installment_commitment',
    'residence_since', 'age', 'existing_credits', 'num_dependents'
]

# ── Prepare raw data (label-encode cats, no scaling) ─────────────────────────
def prepare_raw(df):
    df = df.copy()
    le_dict = {}
    for col in CAT_FEATURES:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    X = df.drop(columns=['class'])
    y = df['class']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, le_dict

# ── Train pipeline (scaling inside) ──────────────────────────────────────────
def train_pipeline(X_train, y_train):
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model',  GradientBoostingClassifier(n_estimators=100, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    pickle.dump(pipe, open('outputs/pipeline.pkl', 'wb'))
    print("Pipeline trained and saved.")
    return pipe

# ── DiCE setup ────────────────────────────────────────────────────────────────
def setup_dice(X_train, y_train, pipeline):
    df_train = X_train.copy()
    df_train['class'] = y_train.values

    d = dice_ml.Data(
        dataframe=df_train,
        continuous_features=CONT_FEATURES,
        outcome_name='class'
    )
    m = dice_ml.Model(model=pipeline, backend='sklearn')
    exp = dice_ml.Dice(d, m, method='genetic')
    return exp

ACTIONABLE = [
    'duration', 'credit_amount', 'installment_commitment',
    'savings_status', 'purpose', 'other_payment_plans', 'other_parties'
]

def generate_counterfactuals(exp, X_test, y_test, pipeline, n_instances=3, n_cf=3):
    y_pred = pipeline.predict(X_test)
    denied_mask = (y_test.values == 0) & (y_pred == 0)
    denied = X_test[denied_mask].head(n_instances)

    print(f"\nGenerating counterfactuals for {len(denied)} denied applicants...\n")
    results = []

    for i, (idx, row) in enumerate(denied.iterrows()):
        instance = row.to_frame().T.reset_index(drop=True)
        try:
            permitted_range = {
                'credit_amount': [500, int(instance['credit_amount'].values[0])],
                'duration': [6, int(instance['duration'].values[0])]
            }
            cf = exp.generate_counterfactuals(
                instance,
                total_CFs=n_cf,
                desired_class='opposite',
                features_to_vary=ACTIONABLE,
                permitted_range=permitted_range
            )
            results.append((i+1, instance, cf))
            print(f"── Applicant {i+1} ──")
            cf.visualize_as_dataframe(show_only_changes=True)

            print("\n=== SUMMARY для Applicant", i+1, "===")
            cf_df = cf.cf_examples_list[0].final_cfs_df.drop(columns=['class'], errors='ignore')
            for j, cf_row in enumerate(cf_df.to_dict('records')):
                changes = []
                for col in ACTIONABLE:
                    if col in cf_row and str(cf_row[col]) != '-':
                        orig_val = instance[col].values[0]
                        if cf_row[col] != orig_val:
                            changes.append(f"{col}: {orig_val} → {cf_row[col]}")
                if changes:
                    print(f"  CF{j}: {', '.join(changes)}")
                else:
                    print(f"  CF{j}: no changes (bug)")
            print("=" * 40)

        except Exception as e:
            print(f"Applicant {i+1} failed: {e}")

    return results
# ── Plot CF comparison ────────────────────────────────────────────────────────
def plot_cf_comparison(instance, cf_df, applicant_num):
    orig = instance.iloc[0]
    cf   = cf_df.iloc[0].drop('class', errors='ignore')

    changed = [f for f in orig.index if f in cf.index and orig[f] != cf[f]]
    if not changed:
        print(f"No changes for applicant {applicant_num}")
        return

    orig_vals = [float(orig[f]) for f in changed]
    cf_vals   = [float(cf[f])   for f in changed]
    x = np.arange(len(changed))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, orig_vals, w, label='Original (Denied)',      color='#e74c3c', alpha=0.85)
    ax.bar(x + w/2, cf_vals,   w, label='Counterfactual (Approved)', color='#2ecc71', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(changed, rotation=30, ha='right')
    ax.set_title(f'Applicant {applicant_num}: What needs to change?')
    ax.legend()
    plt.tight_layout()
    path = f'outputs/cf_applicant_{applicant_num}.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

# ── SHAP local explanation ────────────────────────────────────────────────────
def shap_local(pipeline, X_train, instance, applicant_num):
    model   = pipeline.named_steps['model']
    scaler  = pipeline.named_steps['scaler']

    X_train_sc  = scaler.transform(X_train)
    instance_sc = scaler.transform(instance)

    explainer = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(instance_sc)
    sv = shap_vals[0] if isinstance(shap_vals, list) else shap_vals[0]

    plt.figure()
    shap.waterfall_plot(
        shap.Explanation(
            values=sv,
            base_values=explainer.expected_value if not isinstance(explainer.expected_value, list)
                        else explainer.expected_value[1],
            data=instance_sc[0],
            feature_names=list(X_train.columns)
        ),
        show=False
    )
    plt.title(f'SHAP — Applicant {applicant_num}')
    plt.tight_layout()
    path = f'outputs/shap_applicant_{applicant_num}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = load_data()
    X_train, X_test, y_train, y_test, le_dict = prepare_raw(df)

    pipeline = train_pipeline(X_train, y_train)

    exp = setup_dice(X_train, y_train, pipeline)
    results = generate_counterfactuals(exp, X_test, y_test, pipeline)

    for applicant_num, instance, cf_obj in results:
        cf_df = cf_obj.cf_examples_list[0].final_cfs_df
        if cf_df is not None and not cf_df.empty:
            plot_cf_comparison(instance, cf_df, applicant_num)
            shap_local(pipeline, X_train, instance, applicant_num)

    print("\nDone. Check outputs/")