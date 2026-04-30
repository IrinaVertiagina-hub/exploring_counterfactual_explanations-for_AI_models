import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
import matplotlib.pyplot as plt
import pickle
import os
from src.preprocess import load_data, preprocess

# ── Train ─────────────────────────────────────────────────────────────────────
def train_models(X_train, y_train):
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'RandomForest':       RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        'GradientBoosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"Trained: {name}")
    return trained

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(models, X_test, y_test):
    results = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        results.append({
            'Model':    name,
            'Accuracy': round(accuracy_score(y_test, y_pred), 4),
            'F1':       round(f1_score(y_test, y_pred), 4),
            'ROC-AUC':  round(roc_auc_score(y_test, y_prob), 4),
        })
        print(f"\n── {name} ──")
        print(classification_report(y_test, y_pred, target_names=['Bad Credit', 'Good Credit']))

    df_results = pd.DataFrame(results).sort_values('ROC-AUC', ascending=False)
    print("\n── Summary ──")
    print(df_results.to_string(index=False))
    return df_results

# ── Feature Importance ────────────────────────────────────────────────────────
def plot_importance(model, feature_names, model_name):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])

    idx = np.argsort(importances)[::-1]
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(feature_names)), importances[idx])
    plt.xticks(range(len(feature_names)), [feature_names[i] for i in idx], rotation=45, ha='right')
    plt.title(f'Feature Importance — {model_name}')
    plt.tight_layout()
    os.makedirs('outputs', exist_ok=True)
    plt.savefig(f'outputs/importance_{model_name}.png', dpi=150)
    plt.close()
    print(f"Saved: outputs/importance_{model_name}.png")

# ── Save best model ───────────────────────────────────────────────────────────
def save_best(models, results):
    best_name = results.iloc[0]['Model']
    best_model = models[best_name]
    pickle.dump(best_model, open('outputs/best_model.pkl', 'wb'))
    print(f"\nBest model: {best_name} → saved to outputs/best_model.pkl")
    return best_name, best_model

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = load_data()
    X_train, X_test, y_train, y_test, features = preprocess(df)

    models = train_models(X_train, y_train)
    results = evaluate(models, X_test, y_test)

    for name, model in models.items():
        plot_importance(model, features, name)

    best_name, best_model = save_best(models, results)