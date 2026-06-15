"""
PhishGuard AI — Advanced Training Pipeline v2
==============================================
Improvements over v1:
  - IP-based URL detection feature
  - Special character ratio feature
  - F1-score as model selection criterion (not accuracy)
  - Saves model metadata (feature names, best model name, real metrics)
    to models/model_meta.json for dynamic UI display
  - Cross-validation with F1 macro scoring
"""

import os
import re
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report,
                             confusion_matrix, roc_curve, auc)
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────
DATASET_PATH    = os.path.join("dataset", "emails.csv")
MODELS_DIR      = "models"
SCREENSHOTS_DIR = "screenshots"

PHISHING_KEYWORDS = [
    "login", "verify", "password", "bank", "urgent", "account",
    "suspended", "click", "confirm", "secure", "update", "limited",
    "immediately", "alert", "warning", "expire", "locked", "claim",
    "winner", "prize", "free", "credit", "ssn", "identity",
    "billing", "unauthorized", "breach", "compromised", "reactivate",
    "validate", "authenticate", "suspend", "terminate"
]

NUMERIC_FEATURE_NAMES = [
    "url_count", "email_length", "keyword_count",
    "exclamation_count", "has_urgent_flag",
    "capital_ratio", "has_ip_url", "special_char_ratio"
]

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────
URL_RE    = re.compile(r'http[s]?://\S+')
IP_URL_RE = re.compile(r'http[s]?://\d{1,3}(\.\d{1,3}){3}')


def count_urls(text: str) -> int:
    return len(URL_RE.findall(text))


def has_ip_url(text: str) -> int:
    """Returns 1 if any URL in text uses an IP address instead of domain."""
    return int(bool(IP_URL_RE.search(text)))


def count_phishing_keywords(text: str) -> int:
    tl = text.lower()
    return sum(1 for kw in PHISHING_KEYWORDS if kw in tl)


def special_char_ratio(text: str) -> float:
    """Ratio of suspicious special chars (!, $, %, @, #) to total length."""
    count = sum(text.count(c) for c in ['!', '$', '%', '@', '#'])
    return count / max(len(text), 1)


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'http[s]?://\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame()
    feats['url_count']          = df['text'].apply(count_urls)
    feats['email_length']       = df['text'].apply(len)
    feats['keyword_count']      = df['text'].apply(count_phishing_keywords)
    feats['exclamation_count']  = df['text'].apply(lambda t: t.count('!'))
    feats['has_urgent_flag']    = df['text'].apply(
        lambda t: int('urgent' in t.lower() or 'immediately' in t.lower()))
    feats['capital_ratio']      = df['text'].apply(
        lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1))
    feats['has_ip_url']         = df['text'].apply(has_ip_url)
    feats['special_char_ratio'] = df['text'].apply(special_char_ratio)
    return feats


# ─────────────────────────────────────────────────────
# PLOT HELPERS
# ─────────────────────────────────────────────────────
def _plot_style():
    plt.style.use('dark_background')
    plt.rcParams.update({
        'figure.facecolor': '#0a0f1e',
        'axes.facecolor':   '#111827',
        'axes.edgecolor':   '#1e293b',
        'axes.labelcolor':  '#e2e8f0',
        'xtick.color':      '#64748b',
        'ytick.color':      '#64748b',
        'grid.color':       '#1e293b',
        'text.color':       '#e2e8f0',
        'font.family':      'DejaVu Sans',
    })


def save_confusion_matrix(cm, name, path):
    _plot_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn_r',
                xticklabels=['Safe', 'Phishing'],
                yticklabels=['Safe', 'Phishing'], ax=ax,
                linewidths=2, linecolor='#0a0f1e',
                annot_kws={'size': 18, 'weight': 'bold'})
    ax.set_title(f'{name} — Confusion Matrix', fontsize=15, pad=14, color='#60a5fa')
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close()
    print(f"  Saved: {path}")


def save_roc_curve(fpr, tpr, roc_auc, name, path):
    _plot_style()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='#60a5fa', lw=2.5,
            label=f'AUC = {roc_auc:.3f}')
    ax.plot([0, 1], [0, 1], color='#475569', lw=1.5, linestyle='--')
    ax.fill_between(fpr, tpr, alpha=0.1, color='#60a5fa')
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'{name} — ROC Curve', fontsize=15, pad=14, color='#60a5fa')
    ax.legend(loc='lower right', fontsize=12, framealpha=0.2)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close()
    print(f"  Saved: {path}")


def save_feature_importance(model, feature_names, path):
    """Bar chart of top-20 TF-IDF + numeric feature importances (RF only)."""
    if not hasattr(model, 'feature_importances_'):
        return
    _plot_style()
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[-20:][::-1]
    top_vals = importances[top_idx]
    top_names = [feature_names[i] if i < len(feature_names) else f'feat_{i}'
                 for i in top_idx]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#f87171' if v > top_vals.mean() else '#60a5fa' for v in top_vals]
    bars = ax.barh(range(len(top_names)), top_vals[::-1], color=colors[::-1],
                   edgecolor='#0a0f1e', linewidth=0.5)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names[::-1], fontsize=10)
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('Top 20 Feature Importances', fontsize=15, pad=14, color='#60a5fa')
    ax.grid(True, axis='x', alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close()
    print(f"  Saved: {path}")


def save_comparison_chart(results, path):
    _plot_style()
    names   = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x       = np.arange(len(names))
    width   = 0.2
    colors  = ['#60a5fa', '#34d399', '#f87171', '#a78bfa']
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = [results[n][m] for n in names]
        bars = ax.bar(x + i * width, vals, width, label=m.capitalize(),
                      color=c, alpha=0.85, edgecolor='#0a0f1e', linewidth=0.6)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.004,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8.5, color=c)
    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison (F1-selected)', fontsize=15, pad=14, color='#60a5fa')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(names, fontsize=12)
    ax.set_ylim(0, 1.13)
    ax.legend(fontsize=11, framealpha=0.2)
    ax.grid(True, axis='y', alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0a0f1e')
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────
def train():
    print("\n" + "="*62)
    print("  PHISHGUARD AI — ADVANCED MODEL TRAINING v2")
    print("="*62)

    # 1. Load Data
    print("\n[1] Loading dataset ...")
    df = pd.read_csv(DATASET_PATH)
    df.dropna(subset=['text', 'label'], inplace=True)
    df['label'] = df['label'].astype(int)
    n_total    = len(df)
    n_phishing = int(df['label'].sum())
    n_safe     = int((df['label'] == 0).sum())
    print(f"    Total samples : {n_total}")
    print(f"    Phishing (1)  : {n_phishing}")
    print(f"    Safe     (0)  : {n_safe}")

    # 2. Feature Engineering
    print("\n[2] Engineering features ...")
    numeric_df   = extract_numeric_features(df)
    df['clean']  = df['text'].apply(clean_text)

    # 3. TF-IDF
    print("\n[3] Building TF-IDF (bigram, 3000 features) ...")
    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        stop_words='english'
    )
    tfidf_mat = vectorizer.fit_transform(df['clean'])
    tfidf_names = vectorizer.get_feature_names_out().tolist()
    all_feature_names = tfidf_names + NUMERIC_FEATURE_NAMES

    # 4. Combine & split
    X = hstack([tfidf_mat, csr_matrix(numeric_df.values)])
    y = df['label'].values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"    Train: {X_tr.shape[0]}  |  Test: {X_te.shape[0]}")

    # 5. Train
    print("\n[4] Training and evaluating models ...")
    candidate_models = {
        'Logistic Regression': LogisticRegression(
            C=1.0, max_iter=1000, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=42,
            class_weight='balanced', n_jobs=-1),
    }

    results    = {}
    best_model = None
    best_f1    = 0.0
    best_name  = ""

    for name, mdl in candidate_models.items():
        print(f"\n  [{name}]")
        mdl.fit(X_tr, y_tr)
        y_pred = mdl.predict(X_te)
        y_prob = mdl.predict_proba(X_te)[:, 1]

        acc  = float(accuracy_score(y_te, y_pred))
        f1   = float(f1_score(y_te, y_pred, average='weighted'))
        prec = float(precision_score(y_te, y_pred, average='weighted', zero_division=0))
        rec  = float(recall_score(y_te, y_pred, average='weighted', zero_division=0))
        cm   = confusion_matrix(y_te, y_pred)
        fpr, tpr, _ = roc_curve(y_te, y_prob)
        roc_auc = float(auc(fpr, tpr))

        cv_f1 = cross_val_score(mdl, X, y, cv=5, scoring='f1_weighted')

        results[name] = dict(accuracy=acc, f1=f1, precision=prec,
                             recall=rec, roc_auc=roc_auc,
                             cv_f1_mean=float(cv_f1.mean()),
                             cv_f1_std=float(cv_f1.std()))

        print(f"    Accuracy  : {acc:.4f}")
        print(f"    F1 (w-avg): {f1:.4f}  <- selection criterion")
        print(f"    ROC-AUC   : {roc_auc:.4f}")
        print(f"    CV F1     : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
        print("\n" + classification_report(y_te, y_pred,
                                          target_names=['Safe', 'Phishing']))

        sn = name.lower().replace(' ', '_')
        save_confusion_matrix(cm, name,
            os.path.join(SCREENSHOTS_DIR, f'cm_{sn}.png'))
        save_roc_curve(fpr, tpr, roc_auc, name,
            os.path.join(SCREENSHOTS_DIR, f'roc_{sn}.png'))
        save_feature_importance(mdl, all_feature_names,
            os.path.join(SCREENSHOTS_DIR, f'feat_imp_{sn}.png'))

        if f1 > best_f1:
            best_f1   = f1
            best_model = mdl
            best_name  = name

    save_comparison_chart(results,
        os.path.join(SCREENSHOTS_DIR, 'model_comparison.png'))

    # 6. Save artefacts
    print(f"\n[5] Best model (by F1): {best_name}  (F1={best_f1:.4f})")
    with open(os.path.join(MODELS_DIR, 'phishing_model.pkl'), 'wb') as f:
        pickle.dump(best_model, f)
    with open(os.path.join(MODELS_DIR, 'vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)

    # Save metadata for dynamic UI
    meta = {
        "best_model_name":  best_name,
        "dataset_size":     n_total,
        "n_phishing":       n_phishing,
        "n_safe":           n_safe,
        "tfidf_features":   3000,
        "numeric_features": len(NUMERIC_FEATURE_NAMES),
        "results":          results,
    }
    with open(os.path.join(MODELS_DIR, 'model_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"  Saved: models/phishing_model.pkl")
    print(f"  Saved: models/vectorizer.pkl")
    print(f"  Saved: models/model_meta.json")
    print("\n" + "="*62)
    print("  TRAINING COMPLETE")
    print("="*62 + "\n")
    return results


if __name__ == '__main__':
    train()