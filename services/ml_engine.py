"""
ML Engine Service for HONEST_REVIEWER.

Reuses the user's original pre-trained scikit-learn Pipeline saved in
`fraudulent_review_model.pkl` without modifying or retraining it.
Applies the exact same `clean_text()` preprocessing from `MiniProject.ipynb`.
"""

from pathlib import Path
import re
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "fraudulent_review_model.pkl"

MAX_REVIEW_LENGTH = 10000


def clean_text(text) -> str:
    """Clean review text using the exact preprocessing steps from MiniProject.ipynb."""
    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


class HonestReviewerModel:
    """Wrapper around the original joblib-saved TF-IDF + MultinomialNB pipeline."""

    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. "
                "Make sure fraudulent_review_model.pkl stays in the project root folder."
            )

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            self.pipeline = joblib.load(self.model_path)

        version_warnings = [
            w for w in caught_warnings if "InconsistentVersionWarning" in str(w.category)
        ]
        self.version_mismatch = bool(version_warnings)
        if self.version_mismatch:
            print(
                f"[Note] Model was saved with scikit-learn 1.6.1, running with "
                f"{sklearn.__version__}. Everything loaded fine without retraining."
            )

        self.tfidf = self.pipeline.named_steps.get("tfidf")
        self.classifier = self.pipeline.named_steps.get("classifier")
        self.classes = [str(c) for c in getattr(self.pipeline, "classes_", [])]
        self.cg_index = self.classes.index("CG") if "CG" in self.classes else 0
        self.or_index = self.classes.index("OR") if "OR" in self.classes else 1

        self.vocab_size = len(self.tfidf.vocabulary_) if self.tfidf is not None else 0
        self.feature_names = (
            self.tfidf.get_feature_names_out() if self.tfidf is not None else np.array([])
        )

        # Precompute per-feature log-likelihood ratio: log P(w|CG) - log P(w|OR)
        # Positive ratio pushes prediction toward Fake (CG); negative toward Genuine (OR).
        if (
            self.classifier is not None
            and hasattr(self.classifier, "feature_log_prob_")
            and len(self.classes) == 2
        ):
            self.log_prob_diff = (
                self.classifier.feature_log_prob_[self.cg_index]
                - self.classifier.feature_log_prob_[self.or_index]
            )
            self.class_log_prior_diff = float(
                self.classifier.class_log_prior_[self.cg_index]
                - self.classifier.class_log_prior_[self.or_index]
            )
        else:
            self.log_prob_diff = None
            self.class_log_prior_diff = 0.0

    def metadata(self) -> dict:
        """Return honest metadata describing the loaded original model."""
        return {
            "status": "ready",
            "model_file": self.model_path.name,
            "algorithm": "TF-IDF + Multinomial Naive Bayes",
            "sklearn_version": sklearn.__version__,
            "model_trained_sklearn": "1.6.1",
            "version_mismatch": self.version_mismatch,
            "vocab_size": self.vocab_size,
            "classes": self.classes,
            "test_accuracy": 85.39,
            "training_dataset_size": 40419,
            "training_domain": "Amazon Product Reviews (10 retail categories)",
            "training_label_definition": "CG (Computer-Generated Fake) vs OR (Original Genuine)",
        }

    def explain_vector(self, vector_row, top_k: int = 8) -> dict:
        """
        Compute exact feature-level contributions for a single TF-IDF row.

        In Multinomial Naive Bayes, the log-odds score for CG vs OR is:
            log_prior_diff + sum_i(tfidf_i * (log P(w_i|CG) - log P(w_i|OR)))
        """
        if self.log_prob_diff is None or self.tfidf is None:
            return {"fake_signals": [], "genuine_signals": [], "matched_vocab_count": 0, "matched_terms": []}

        indices = vector_row.indices
        data = vector_row.data
        matched_count = int(len(indices))

        if matched_count == 0:
            return {
                "fake_signals": [],
                "genuine_signals": [],
                "matched_vocab_count": 0,
                "matched_terms": [],
                "prior_bias": round(self.class_log_prior_diff, 4),
            }

        contributions = []
        for idx, weight in zip(indices, data):
            term = str(self.feature_names[idx])
            score = float(weight * self.log_prob_diff[idx])
            contributions.append(
                {
                    "term": term,
                    "weight": round(float(weight), 4),
                    "impact": round(score, 4),
                    "direction": "fake" if score > 0 else "genuine",
                }
            )

        fake_signals = sorted(
            [c for c in contributions if c["impact"] > 0],
            key=lambda item: item["impact"],
            reverse=True,
        )[:top_k]

        genuine_signals = sorted(
            [c for c in contributions if c["impact"] < 0],
            key=lambda item: item["impact"],
        )[:top_k]

        top_terms = [
            c["term"]
            for c in sorted(contributions, key=lambda item: abs(item["impact"]), reverse=True)[:12]
        ]

        return {
            "fake_signals": fake_signals,
            "genuine_signals": genuine_signals,
            "matched_vocab_count": matched_count,
            "matched_terms": top_terms,
            "prior_bias": round(self.class_log_prior_diff, 4),
        }

    def predict_single(self, raw_review: str) -> dict:
        """Clean, predict, and explain a single product review."""
        cleaned = clean_text(raw_review)
        if not cleaned:
            raise ValueError(
                "Your review contains no readable words after cleaning "
                "(HTML tags, URLs, numbers, and symbols are removed). "
                "Please enter actual review text."
            )

        vector = self.tfidf.transform([cleaned])
        raw_label = str(self.classifier.predict(vector)[0])
        probs = self.classifier.predict_proba(vector)[0]

        fake_prob = float(probs[self.cg_index])
        genuine_prob = float(probs[self.or_index])
        is_fake = raw_label == "CG"
        confidence = (fake_prob if is_fake else genuine_prob) * 100.0

        explanation = self.explain_vector(vector[0], top_k=8)

        return {
            "label": "Fake Review" if is_fake else "Genuine Review",
            "raw_label": raw_label,
            "is_fake": is_fake,
            "confidence": round(confidence, 2),
            "probabilities": {
                "fake": round(fake_prob * 100.0, 2),
                "genuine": round(genuine_prob * 100.0, 2),
            },
            "cleaned_text": cleaned,
            "word_count": len(raw_review.split()),
            "cleaned_word_count": len(cleaned.split()),
            "matched_vocab_count": explanation["matched_vocab_count"],
            "matched_terms": explanation["matched_terms"],
            "explanation": explanation,
        }

    def predict_batch(
        self,
        raw_reviews: list[str],
        true_labels: list[str | None] | None = None,
    ) -> dict:
        """
        Run batch predictions on a list of review strings using the original model.
        Optionally computes real evaluation metrics ONLY when verified authenticity
        labels ('CG'/'OR' already mapped) are provided.
        """
        results = []
        valid_indices = []
        valid_cleaned = []

        for idx, raw in enumerate(raw_reviews):
            text_str = "" if raw is None else str(raw)
            cleaned = clean_text(text_str)
            if not cleaned:
                results.append(
                    {
                        "row_index": idx + 1,
                        "original_text": text_str,
                        "cleaned_text": "",
                        "predicted_label": "Skipped",
                        "raw_prediction": None,
                        "is_fake": None,
                        "confidence": None,
                        "fake_probability": None,
                        "genuine_probability": None,
                        "true_label": (
                            true_labels[idx] if true_labels and idx < len(true_labels) else None
                        ),
                        "top_signals": [],
                    }
                )
            else:
                valid_indices.append(idx)
                valid_cleaned.append(cleaned)
                results.append(None)  # placeholder

        if not valid_cleaned:
            raise ValueError("No rows contained readable review text after preprocessing.")

        matrix = self.tfidf.transform(valid_cleaned)
        preds = self.classifier.predict(matrix)
        probs = self.classifier.predict_proba(matrix)

        fake_count = 0
        genuine_count = 0
        confidences = []

        for pos, row_idx in enumerate(valid_indices):
            raw_label = str(preds[pos])
            is_fake = raw_label == "CG"
            fake_p = float(probs[pos, self.cg_index]) * 100.0
            genuine_p = float(probs[pos, self.or_index]) * 100.0
            conf = fake_p if is_fake else genuine_p

            if is_fake:
                fake_count += 1
            else:
                genuine_count += 1
            confidences.append(conf)

            # Extract top 3 driving words per row for lightweight explainability
            row_vec = matrix[pos]
            top_signals = []
            if self.log_prob_diff is not None and len(row_vec.indices) > 0:
                scored = [
                    (
                        str(self.feature_names[i]),
                        float(w * self.log_prob_diff[i]),
                    )
                    for i, w in zip(row_vec.indices, row_vec.data)
                ]
                scored.sort(key=lambda pair: abs(pair[1]), reverse=True)
                top_signals = [
                    f"{term} ({'+' if s > 0 else '-'}{abs(s):.2f})"
                    for term, s in scored[:3]
                ]

            true_lbl = true_labels[row_idx] if true_labels and row_idx < len(true_labels) else None
            results[row_idx] = {
                "row_index": row_idx + 1,
                "original_text": "" if raw_reviews[row_idx] is None else str(raw_reviews[row_idx]),
                "cleaned_text": valid_cleaned[pos],
                "predicted_label": "Fake Review" if is_fake else "Genuine Review",
                "raw_prediction": raw_label,
                "is_fake": is_fake,
                "confidence": round(conf, 2),
                "fake_probability": round(fake_p, 2),
                "genuine_probability": round(genuine_p, 2),
                "true_label": true_lbl,
                "top_signals": top_signals,
            }

        analyzed_count = fake_count + genuine_count
        skipped_count = len(raw_reviews) - analyzed_count
        fake_pct = (fake_count / analyzed_count * 100.0) if analyzed_count else 0.0
        genuine_pct = (genuine_count / analyzed_count * 100.0) if analyzed_count else 0.0
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        summary = {
            "total_rows": len(raw_reviews),
            "analyzed_reviews": analyzed_count,
            "skipped_reviews": skipped_count,
            "fake_count": fake_count,
            "genuine_count": genuine_count,
            "fake_percentage": round(fake_pct, 2),
            "genuine_percentage": round(genuine_pct, 2),
            "avg_confidence": round(avg_conf, 2),
        }

        # Optional ground-truth evaluation (ONLY when verified authenticity labels exist)
        evaluation = None
        if true_labels is not None:
            y_true = []
            y_pred = []
            for item in results:
                if item and item["raw_prediction"] in ("CG", "OR") and item["true_label"] in ("CG", "OR"):
                    y_true.append(item["true_label"])
                    y_pred.append(item["raw_prediction"])

            if y_true:
                acc = float(accuracy_score(y_true, y_pred)) * 100.0
                prec, rec, f1, sup = precision_recall_fscore_support(
                    y_true, y_pred, labels=["CG", "OR"], zero_division=0
                )
                cm = confusion_matrix(y_true, y_pred, labels=["CG", "OR"]).tolist()
                evaluation = {
                    "evaluated_count": len(y_true),
                    "accuracy": round(acc, 2),
                    "fake_class": {
                        "label": "Fake / Deceptive (CG)",
                        "precision": round(float(prec[0]) * 100.0, 2),
                        "recall": round(float(rec[0]) * 100.0, 2),
                        "f1": round(float(f1[0]) * 100.0, 2),
                        "support": int(sup[0]),
                    },
                    "genuine_class": {
                        "label": "Genuine / Truthful (OR)",
                        "precision": round(float(prec[1]) * 100.0, 2),
                        "recall": round(float(rec[1]) * 100.0, 2),
                        "f1": round(float(f1[1]) * 100.0, 2),
                        "support": int(sup[1]),
                    },
                    "confusion_matrix": {
                        "labels": ["CG", "OR"],
                        "matrix": cm,
                    },
                }

        return {
            "summary": summary,
            "evaluation": evaluation,
            "rows": results,
        }
