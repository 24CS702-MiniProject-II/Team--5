# HONEST_REVIEWER – AI-Powered Fake Review Detection System

A full-stack college mini project built with **Python Flask, SQLite, HTML, CSS, JavaScript, Scikit-learn, Pandas, Joblib, and ReportLab**.

It **reuses your original pre-trained model** (`fraudulent_review_model.pkl`) and applies the **exact same `clean_text()` preprocessing** from `MiniProject.ipynb`. None of your original files are modified, overwritten, or retrained.

---

## Project Structure

```text
MiniProject_6th_SEM/
├── MiniProject.ipynb                # Original Colab notebook (unchanged)
├── fraudulent_review_model.pkl      # Original trained pipeline (unchanged)
├── sample_datasets/
│   ├── fake reviews dataset.csv     # Original training dataset (unchanged)
│   └── deceptive-opinion.csv        # Original copy kept untouched
├── datasets/
│   └── deceptive-opinion.csv        # Additional Kaggle dataset (copied here)
├── uploads/                         # Validated user CSV uploads (auto-created)
├── honest_reviewer.db               # SQLite database (auto-created on startup)
├── app.py                           # Flask backend server & REST APIs
├── services/
│   ├── ml_engine.py                 # Original model loader, clean_text(), Explainable AI
│   ├── dataset_manager.py           # Flexible CSV column detection & validation
│   ├── database.py                  # SQLite schema & connection helpers
│   └── report_generator.py          # Downloadable CSV & PDF reports
├── templates/
│   └── index.html                   # HONEST_REVIEWER responsive dashboard
├── static/
│   ├── style.css                    # White + purple & blue premium light theme
│   └── script.js                    # Dashboard logic, charts, auth, CSV upload
└── requirements.txt
```

---

## Features

- **AI Fake Review Detection:** Predicts **Genuine Review (`OR`)** or **Fake Review (`CG`)** with probability scores.
- **Explainable AI:** Shows the exact words and 2-word phrases pushing each prediction toward Fake or Genuine using `MultinomialNB` log-likelihood ratios × TF-IDF weights.
- **Analytics Dashboard:** KPI cards, Genuine vs. Fake SVG doughnut chart, and recent activity.
- **CSV Batch Detection:** Drag-and-drop CSV upload (max 10 MB, 50,000 rows), flexible column detection (`text`, `text_`, `review`, `review_text`, `comment`, `content`, `feedback`, etc.), and pagination/filtering.
- **Dataset Management:** Inspects columns, missing values, duplicates, word lengths, and cross-domain warnings. Clearly separates sentiment columns (`polarity`, `sentiment`, `rating`) from true authenticity labels (`label`, `deceptive`).
- **Downloadable CSV & PDF Reports:** Exports complete batch results as CSV or a formatted summary PDF report.
- **User Authentication:** Secure Register / Login / Logout using Werkzeug salted password hashing (`generate_password_hash` / `check_password_hash`). Passwords are never exposed or stored in plain text.
- **Private Review History:** Saved per logged-in user in SQLite with search, filter, and delete actions.

---

## Important Model Compatibility Note

Your original `fraudulent_review_model.pkl` was trained on **short Amazon product reviews** (median 39 words) contrasting **computer-generated (`CG`)** vs **original (`OR`)** reviews (`85.39%` test accuracy).

When tested on the **Deceptive Opinion Spam Corpus** (`datasets/deceptive-opinion.csv`, long Chicago hotel reviews averaging ~150 words, human-written deceptive vs truthful):
- Predicted Genuine (`OR`): **1,600 / 1,600 (100%)**
- Predicted Fake (`CG`): **0 / 1,600 (0%)**
- Cross-dataset accuracy: **50.00%**

HONEST_REVIEWER displays these real results and compatibility warnings honestly so you can explain domain shift clearly in your project report and viva.

---

## How to Run

1. Open a terminal in the project folder:
   ```powershell
   cd "C:\Users\ragur\OneDrive\Desktop\MiniProject_6th_SEM"
   ```
2. Install packages (only needed once if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
3. Start the server:
   ```powershell
   python app.py
   ```
4. Open your browser at: **http://127.0.0.1:5000**
5. Stop the server anytime with **`Ctrl + C`**.
