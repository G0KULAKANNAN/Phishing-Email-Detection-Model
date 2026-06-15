# 🛡️ PhishGuard AI — Phishing Email Detection

> **Production-quality ML web application** that classifies emails as **Phishing ❌** or **Safe ✅** using machine learning, with probability scores and risk-level analysis.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.3%2B-black?style=flat-square&logo=flask)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-orange?style=flat-square&logo=scikit-learn)

---

## ✨ Features

- 🤖 **Dual ML models** — Logistic Regression + Random Forest (best auto-selected)
- 📊 **TF-IDF vectorization** with bi-gram support (3000 features)
- 🔢 **Engineered features** — URL count, email length, keyword frequency, capital ratio
- 🎯 **Risk levels** — Low / Medium / High with actionable security tips
- 🔍 **Keyword highlighting** — Phishing keywords and URLs highlighted in results
- 🌐 **Modern UI** — Glassmorphism dark theme with particle animations
- 📱 **Responsive** — Works on desktop and mobile
- ⚡ **Fast** — Sub-100ms inference time

---

## 📁 Project Structure

```
Phishing-Email-Detection/
├── app.py               # Flask web application
├── train_model.py       # ML training pipeline
├── requirements.txt     # Python dependencies
├── dataset/
│   └── emails.csv       # Training dataset (text, label)
├── models/
│   ├── phishing_model.pkl
│   └── vectorizer.pkl
├── templates/
│   └── index.html       # Frontend UI
├── static/
│   ├── style.css        # Cybersecurity dark theme
│   └── script.js        # Interactive JS (particles, API)
└── screenshots/
    ├── cm_logistic_regression.png
    ├── cm_random_forest.png
    ├── roc_logistic_regression.png
    ├── roc_random_forest.png
    └── model_comparison.png
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/GOKULAKANNAN/phishing-email-detection.git
cd phishing-email-detection
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train_model.py
```

This will:
- Load and clean the dataset
- Extract TF-IDF + numeric features
- Train Logistic Regression and Random Forest
- Save evaluation plots to `screenshots/`
- Save the best model to `models/`

### 3. Run the App

```bash
python app.py
```

Open your browser at **http://localhost:5000**

---

## 📊 Dataset

The model is trained on a curated phishing dataset combining:
- **Enron email corpus** (legitimate enterprise communication)
- **Public phishing corpora** (actual phishing attacks)

This ensures the model learns real-world language patterns, avoiding synthetic keywords or naive rules.

---

## 🧠 Machine Learning Pipeline

```
Raw Email Text
      │
      ▼
┌─────────────────┐
│  Text Cleaning  │  → lowercase, remove URLs, strip special chars
└─────────────────┘
      │
      ├──────────────────────────────────────────┐
      ▼                                          ▼
┌─────────────────┐                  ┌─────────────────────────┐
│ TF-IDF (3000)   │                  │  Numeric Features (6)   │
│ Bi-gram (1,2)   │                  │  - URL count            │
│ Sublinear TF    │                  │  - Email length         │
└─────────────────┘                  │  - Keyword count        │
      │                              │  - Exclamation count    │
      └──────────────┬───────────────┘  - Has urgent flag     │
                     │                  - Capital ratio        │
                     ▼                                         │
            ┌────────────────┐        ──────────────────────────
            │ Sparse Matrix  │  hstack of TF-IDF + numeric
            │ (TF-IDF + num) │
            └────────────────┘
                     │
         ┌───────────┴───────────┐
         ▼                       ▼
  Logistic Regression      Random Forest
         │                       │
         └───────────┬───────────┘
                     ▼
              Best Model (by accuracy)
                     │
                     ▼
         Prediction + Probability
```

---

## 📊 Model Evaluation

| Metric    | Logistic Regression | Random Forest|
|-----------|--------------------:|-------------:|
| Accuracy  | ~95%+               | ~95%+        |
| Precision | High                | High         |
| Recall    | High                | High         |
| F1-Score  | High                | High         |

> Exact numbers depend on your dataset and train/test split.

Evaluation plots are saved to `screenshots/`:
- Confusion Matrix (both models)
- ROC Curve (both models)
- Side-by-side Model Comparison bar chart

---

## 🔌 API Reference

### `POST /predict`

**Request:**
```json
{
  "email_text": "Your account has been suspended. Verify now at http://fake.com"
}
```

**Response:**
```json
{
  "prediction":     "Phishing",
  "is_phishing":    true,
  "probability":    94.27,
  "risk_level":     "High",
  "message":        "HIGH RISK! Do not click any links or provide personal information.",
  "tips":           ["Do NOT click any links in this email.", "..."],
  "found_keywords": ["verify", "account", "suspended"],
  "url_count":      1,
  "email_length":   68,
  "highlighted":    "...HTML with <mark> tags..."
}
```

### `GET /health`

Returns model load status.

---

## 🎨 UI Features

| Feature              | Details                                  |
|----------------------|------------------------------------------|
| Dark theme           | `#060a13` base with blue/red gradients   |
| Glassmorphism card   | `backdrop-filter: blur(24px)` + borders  |
| Particle background  | Canvas-drawn network with connecting lines |
| Animated orbs        | 3 drifting gradient blobs                |
| Progress bar         | Animated, color-coded by risk level      |
| Keyword highlights   | Red for keywords, yellow for URLs        |
| Loading spinner      | SVG stroke-dash animation                |
| Error toasts         | Floating notification with fade-out      |

---

## 🔑 Phishing Indicators Detected

The model flags the following as threat signals:

> `login` · `verify` · `password` · `bank` · `urgent` · `account` · `suspended` · `click` · `confirm` · `secure` · `update` · `limited` · `immediately` · `alert` · `warning` · `expire` · `locked` · `claim` · `winner` · `prize` · `free` · `credit` · `ssn` · `identity`

---

## 📸 Screenshots

Screenshots saved in `screenshots/` after training.

---

## ⚠️ Disclaimer

This tool is for **educational and research purposes only**. Do not use as the sole basis for security decisions in production systems.

---

## 📄 License

MIT License — free for personal and educational use.
