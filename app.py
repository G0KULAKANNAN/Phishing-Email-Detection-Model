

import os
import re
import json
import pickle
import logging
import numpy as np
from flask import Flask, render_template, request, jsonify
from scipy.sparse import hstack, csr_matrix

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────
PHISHING_KEYWORDS = [
    "login", "verify", "password", "bank", "urgent", "account",
    "suspended", "click", "confirm", "secure", "update", "limited",
    "immediately", "alert", "warning", "expire", "locked", "claim",
    "winner", "prize", "free", "credit", "ssn", "identity",
    "billing", "unauthorized", "breach", "compromised", "reactivate",
    "validate", "authenticate", "suspend", "terminate"
]

URGENCY_WORDS = [
    "urgent", "immediately", "right now", "act now", "within 24",
    "expire", "expires", "expiring", "limited time", "act fast",
    "last chance", "final notice", "deadline", "time sensitive",
    "respond now", "asap", "today only"
]


NUMERIC_FEATURE_NAMES = [
    "url_count", "email_length", "keyword_count",
    "exclamation_count", "has_urgent_flag",
    "capital_ratio", "has_ip_url", "special_char_ratio"
]


RISK_ACTIONS = {
    "Low": [
        "Verify the sender address before replying.",
        "Do not share sensitive information over email."
    ],
    "Medium": [
        "Do not click links — visit the official site directly.",
        "Verify the sender through a separate channel.",
        "Check the URL domain carefully before clicking."
    ],
    "High": [
        "Do NOT click any links or open attachments.",
        "Do NOT enter any credentials or personal data.",
        "Report this email to your security team.",
        "Delete it from inbox and trash immediately."
    ],
}

EXAMPLE_EMAILS = {
    "phishing_1": {
        "label": "Phishing — Bank Account Alert",
        "text": (
            "Subject: URGENT: Your account has been suspended\n\n"
            "Dear Customer,\n\n"
            "We have detected unauthorized access to your bank account. "
            "Your account has been temporarily suspended for security reasons.\n\n"
            "You must verify your identity immediately to avoid permanent deletion.\n\n"
            "Click here to restore access: http://secure-bank-verify.net/login?token=xK92\n\n"
            "Failure to verify within 24 hours will result in permanent account closure.\n\n"
            "Banking Security Team"
        )
    },
    "phishing_2": {
        "label": "Phishing — Prize Winner Scam",
        "text": (
            "Subject: Congratulations! You've WON $1,000,000!!\n\n"
            "Dear Winner,\n\n"
            "You have been selected as our lucky prize winner! "
            "Claim your FREE $1,000,000 reward immediately!\n\n"
            "Enter your credit card details to claim: http://winner-claim-prize.com/verify\n\n"
            "This offer expires in 24 hours. Act NOW!!!\n\n"
            "Lottery International Team"
        )
    },
    "safe_1": {
        "label": "Safe — Team Meeting Reminder",
        "text": (
            "Subject: Team sync — Thursday 2pm\n\n"
            "Hi Sarah,\n\n"
            "Just a reminder about our team sync on Thursday at 2pm. "
            "I've shared the agenda on the shared drive — please review before the call.\n\n"
            "Main topics:\n"
            "- Q3 roadmap review\n"
            "- Design handoff timeline\n"
            "- Client feedback on the proposal\n\n"
            "Let me know if you have any conflicts.\n\n"
            "Thanks,\nJames"
        )
    },
    "safe_2": {
        "label": "Safe — Order Confirmation",
        "text": (
            "Subject: Your order #84721 has shipped\n\n"
            "Hello,\n\n"
            "Good news — your order has been dispatched and is on its way.\n\n"
            "Order #84721\n"
            "Estimated delivery: 3-5 business days\n\n"
            "You can track your shipment through your account on our website.\n\n"
            "Thank you for your purchase.\n\n"
            "Customer Support Team"
        )
    },
}


# ─────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────
MODELS_DIR = "models"
model      = None
vectorizer = None
model_meta = {}


def load_models():
    global model, vectorizer, model_meta
    try:
        with open(os.path.join(MODELS_DIR, 'phishing_model.pkl'), 'rb') as f:
            model = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'vectorizer.pkl'), 'rb') as f:
            vectorizer = pickle.load(f)
        meta_path = os.path.join(MODELS_DIR, 'model_meta.json')
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                model_meta = json.load(f)
        logger.info(f"Model loaded: {model_meta.get('best_model_name', 'unknown')}")
    except FileNotFoundError as e:
        logger.error(f"Model not found: {e}. Run train_model.py first.")


load_models()


# ─────────────────────────────────────────────────────
# FEATURE HELPERS
# ─────────────────────────────────────────────────────
URL_RE    = re.compile(r'http[s]?://\S+')
IP_URL_RE = re.compile(r'http[s]?://\d{1,3}(\.\d{1,3}){3}')


def extract_urls(text):    return URL_RE.findall(text)
def has_ip_url(text):      return int(bool(IP_URL_RE.search(text)))
def count_urls(text):      return len(URL_RE.findall(text))

def special_char_ratio(text):
    return sum(text.count(c) for c in ['!', '$', '%', '@', '#']) / max(len(text), 1)

def count_phishing_keywords(text):
    tl = text.lower()
    return sum(1 for kw in PHISHING_KEYWORDS if kw in tl)

def extract_found_keywords(text):
    tl = text.lower()
    return [kw for kw in PHISHING_KEYWORDS if kw in tl]

def extract_found_urgency_words(text):
    tl = text.lower()
    return [w for w in URGENCY_WORDS if w in tl]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http[s]?://\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def build_numeric_vector(text):
    cap_r = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    return [
        count_urls(text), len(text), count_phishing_keywords(text),
        text.count('!'),
        int('urgent' in text.lower() or 'immediately' in text.lower()),
        cap_r, has_ip_url(text), special_char_ratio(text),
    ]


# ─────────────────────────────────────────────────────
# REAL FEATURE IMPORTANCE (LR weights)
# ─────────────────────────────────────────────────────
def get_feature_weights(tfidf_vec, n=6):
    """
    For Logistic Regression:
      Returns top-N words with their actual LR coefficient * TF-IDF score.
      This is real explainability, not fake rule-based logic.

    Format: [{"word": "verify", "weight": 0.42, "direction": "phishing"}, ...]
    """
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.ensemble import RandomForestClassifier as RFC

    feature_names  = vectorizer.get_feature_names_out()
    tfidf_array    = tfidf_vec.toarray()[0]
    nonzero_idx    = np.nonzero(tfidf_array)[0]

    if not len(nonzero_idx):
        return []

    if isinstance(model, LR):
        # coef_[0][i] = log-odds contribution for class 1 (phishing)
        coefs  = model.coef_[0]
        # contribution = lr_weight * tfidf_score  (only TF-IDF features)
        tfidf_coefs = coefs[:len(feature_names)]
        contribs = {}
        for idx in nonzero_idx:
            if idx < len(feature_names):
                w = float(tfidf_coefs[idx] * tfidf_array[idx])
                if w != 0:
                    contribs[feature_names[idx]] = w

        # Sort by absolute contribution, phishing direction first
        sorted_items = sorted(contribs.items(), key=lambda x: x[1], reverse=True)
        result = []
        for word, w in sorted_items[:n]:
            result.append({
                "word":      word,
                "weight":    round(abs(w), 3),
                "direction": "phishing" if w > 0 else "safe"
            })
        return result

    elif isinstance(model, RFC):
        # For RF, use feature importance as proxy (less interpretable but honest)
        importances = model.feature_importances_
        scores = {}
        for idx in nonzero_idx:
            if idx < len(feature_names) and idx < len(importances):
                scores[feature_names[idx]] = float(importances[idx])
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [{"word": w, "weight": round(v, 3), "direction": "phishing"}
                for w, v in sorted_items[:n] if v > 0]
    return []


# ─────────────────────────────────────────────────────
# RISK SCORING
# ─────────────────────────────────────────────────────
def compute_risk_score(prob, found_kws, urls, email_length):
    """
    Weighted risk score 0-100.
    Weights: ML prob (45%) + keyword density (25%) + URL risk (20%) + length anomaly (10%)
    """
    kw_sc  = min(len(found_kws) / 10.0, 1.0)
    url_sc = (1.0 if len(urls) >= 3 else 0.7 if len(urls) == 2
              else 0.5 if len(urls) == 1 else 0.0)
    len_sc = (0.6 if email_length < 50 or email_length > 2000
              else 0.35 if email_length < 150 else 0.1)
    raw = 0.45*prob + 0.25*kw_sc + 0.20*url_sc + 0.10*len_sc
    return round(min(raw * 100, 99.0), 1)


def get_risk_level(score):
    return "Low" if score < 35 else "Medium" if score < 65 else "High"


def get_confidence_label(prob):
    """
    Returns honest confidence label. Never claims absolute certainty.
    Near-boundary cases (0.40-0.65) flagged as uncertain.
    """
    if prob >= 0.92:    return "High confidence"
    elif prob >= 0.75:  return "Moderate-high confidence"
    elif prob >= 0.60:  return "Moderate confidence"
    elif prob >= 0.40:  return "Low confidence — near decision boundary"
    else:               return "High confidence (safe)"


def build_top_reasons(text, found_kws, urls, ip_url, prob, feature_weights):
    """
    Build exactly 3-5 concise, honest reasons backed by real signals.
    No repetition. No fluff. Priority order: LR weights > URL > keywords > structure.
    """
    reasons = []
    tl = text.lower()

    # 1. Real ML feature weights (most credible signal)
    phishing_words = [fw for fw in feature_weights if fw["direction"] == "phishing"]
    if phishing_words:
        top = phishing_words[:3]
        word_str = ", ".join(f'"{w["word"]}" (+{w["weight"]})' for w in top)
        reasons.append({
            "icon": "🧠",
            "text": f"Model weights flagged: {word_str}",
            "type": "ml"
        })

    # 2. URL signal
    if ip_url:
        reasons.append({
            "icon": "🔗",
            "text": "IP-based URL detected — legitimate sites use domain names, not raw IPs",
            "type": "url"
        })
    elif len(urls) > 0:
        reasons.append({
            "icon": "🔗",
            "text": f"{len(urls)} external link(s) embedded — common social engineering tactic",
            "type": "url"
        })

    # 3. Urgency / pressure
    urgency_words = [w for w in ['urgent', 'immediately', 'act now', 'within 24', 'expire']
                     if w in tl]
    if urgency_words:
        reasons.append({
            "icon": "⏱",
            "text": f"Urgency pressure language: \"{urgency_words[0]}\" — designed to bypass rational thinking",
            "type": "urgency"
        })

    # 4. Threat language
    threat_words = [w for w in ['suspended', 'locked', 'terminated', 'deleted', 'blocked', 'compromised']
                    if w in tl]
    if threat_words:
        reasons.append({
            "icon": "⚠",
            "text": f"Threatening language: \"{threat_words[0]}\" — creates fear to force action",
            "type": "threat"
        })

    # 5. Financial targeting
    financial_words = [w for w in ['bank', 'credit', 'ssn', 'billing', 'payment', 'password']
                       if w in tl]
    if financial_words and len(reasons) < 5:
        reasons.append({
            "icon": "💳",
            "text": f"Targets sensitive data: \"{financial_words[0]}\" — identity/financial theft indicator",
            "type": "financial"
        })

    # Cap at 5 reasons
    return reasons[:5] if reasons else [{
        "icon": "ℹ",
        "text": "No strong individual indicators — low composite risk score",
        "type": "none"
    }]


# ─────────────────────────────────────────────────────
# HIGHLIGHT ENGINE
# ─────────────────────────────────────────────────────
def highlight_text(raw_text):
    segments, last_end = [], 0
    for m in URL_RE.finditer(raw_text):
        segments.append(('text', raw_text[last_end:m.start()]))
        segments.append(('url', m.group(0)))
        last_end = m.end()
    segments.append(('text', raw_text[last_end:]))

    result = ""
    for kind, chunk in segments:
        if kind == 'url':
            result += f'<mark class="url-highlight">{chunk}</mark>'
        else:
            for kw in sorted(PHISHING_KEYWORDS, key=len, reverse=True):
                chunk = re.sub(rf'(?i)\b({re.escape(kw)})\b',
                               r'<mark class="kw-highlight">\1</mark>', chunk)
            result += chunk
    return result


# ─────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None or vectorizer is None:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'}), 503

    data = request.get_json(silent=True)
    if not data or 'email_text' not in data:
        return jsonify({'error': 'No email_text provided.'}), 400

    email_text = data['email_text'].strip()
    if not email_text:
        return jsonify({'error': 'Email text is empty.'}), 400

    # Features
    cleaned   = clean_text(email_text)
    tfidf_vec = vectorizer.transform([cleaned])
    numeric   = build_numeric_vector(email_text)
    X_input   = hstack([tfidf_vec, csr_matrix(np.array(numeric).reshape(1, -1))])

    # Prediction
    prediction = int(model.predict(X_input)[0])
    prob       = float(model.predict_proba(X_input)[0][1])
    # Never display 100% — cap display probability at 0.97
    display_prob = min(prob, 0.97)

    # Feature importance
    feature_weights = get_feature_weights(tfidf_vec)
    found_kws       = extract_found_keywords(email_text)
    found_urgency   = extract_found_urgency_words(email_text)
    urls            = extract_urls(email_text)
    ip_url          = bool(has_ip_url(email_text))

    # Risk
    risk_score = compute_risk_score(prob, found_kws, urls, len(email_text))
    risk_level = get_risk_level(risk_score)

    # Near-boundary uncertainty flag
    near_boundary = 0.38 <= prob <= 0.62
    confidence_label = get_confidence_label(prob)

    # Reasons
    reasons = build_top_reasons(email_text, found_kws, urls, ip_url,
                                prob, feature_weights)

    label = "Phishing" if prediction == 1 else "Safe"

    flagged_items = {
        "urls":              urls,
        "urgent_words":      found_urgency,
        "phishing_keywords": found_kws
    }

    return jsonify({
        "prediction":        label,
        "is_phishing":       prediction == 1,
        "probability":       round(display_prob * 100, 1),
        "confidence_label":  confidence_label,
        "near_boundary":     near_boundary,

        "risk_score":        risk_score,
        "risk_level":        risk_level,
        "actions":           RISK_ACTIONS[risk_level],

        "reasons":           reasons,
        "feature_weights":   feature_weights,
        "flagged_items":     flagged_items,
        "found_keywords":    found_kws,
        "urls":              urls,
        "has_ip_url":        ip_url,

        "email_length":      len(email_text),
        "exclamation_count": email_text.count('!'),
        "highlighted":       highlight_text(email_text),
    })


@app.route('/model-stats')
def model_stats():
    """Only meaningful fields — no decorative numbers."""
    if not model_meta:
        return jsonify({'error': 'No metadata. Run train_model.py.'}), 404
    best   = model_meta.get('best_model_name', '')
    best_r = model_meta.get('results', {}).get(best, {})
    cv_f1  = best_r.get('cv_f1_mean', 0)
    return jsonify({
        "model_type":    best,
        "vectorizer":    "TF-IDF (bigram)",
        "dataset_size":  model_meta.get('dataset_size', 0),
        "cv_f1":         round(cv_f1 * 100, 1),
        "roc_auc":       round(best_r.get('roc_auc', 0) * 100, 1),
        "note":          "Scores from 5-fold cross-validation on training set"
    })


@app.route('/examples')
def examples():
    """Returns example emails for the UI sample picker."""
    return jsonify(EXAMPLE_EMAILS)


@app.route('/health')
def health():
    return jsonify({
        'status':      'ok',
        'model':       model_meta.get('best_model_name', 'unknown'),
        'model_ready': model is not None,
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)