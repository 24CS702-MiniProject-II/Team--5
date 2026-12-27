"""
Dataset Management & Schema Inspection Service for HONEST_REVIEWER.

- Recognizes diverse CSV column names for review text.
- Strictly separates real authenticity labels (CG/OR, fake/genuine, deceptive/truthful)
  from sentiment/rating columns (polarity, sentiment, rating, stars).
- Never invents missing labels or treats sentiment as authenticity.
- Reports missing values, duplicates, word lengths, and cross-domain warnings honestly.
"""

from pathlib import Path
import re

import pandas as pd

from services.ml_engine import clean_text

# Common candidate names for review text columns (lowercased, normalized)
REVIEW_TEXT_CANDIDATES = [
    "text_",
    "text",
    "review_text",
    "reviewtext",
    "review",
    "reviews",
    "review_body",
    "body",
    "content",
    "comment",
    "comments",
    "feedback",
    "message",
    "opinion",
    "summary",
    "description",
    "user_review",
    "product_review",
]

# Common candidate names for authenticity label columns
AUTHENTICITY_COL_CANDIDATES = [
    "label",
    "deceptive",
    "is_fake",
    "fake",
    "authenticity",
    "authentic",
    "verdict",
    "target",
    "class",
    "fraudulent",
    "is_deceptive",
    "spam",
    "is_spam",
]

# Columns that represent sentiment or ratings — NEVER treat as fake/genuine labels!
SENTIMENT_COL_NAMES = {
    "polarity",
    "sentiment",
    "emotion",
    "tone",
    "rating",
    "ratings",
    "stars",
    "star_rating",
    "score",
    "overall",
}

# Verified authenticity value mappings (lowercased string -> canonical model label 'CG' or 'OR')
AUTHENTICITY_VALUE_MAP = {
    # Original dataset codes
    "cg": "CG",
    "computer-generated": "CG",
    "computer generated": "CG",
    "fake": "CG",
    "fraudulent": "CG",
    "deceptive": "CG",
    "spam": "CG",
    "bot": "CG",
    "ai": "CG",
    "1": None,  # numeric 0/1 alone is ambiguous unless column name explicitly signals fake/deceptive
    "0": None,
    # Genuine codes
    "or": "OR",
    "original": "OR",
    "genuine": "OR",
    "real": "OR",
    "truthful": "OR",
    "authentic": "OR",
    "legitimate": "OR",
    "ham": "OR",
    "human": "OR",
}

# Sentiment values explicitly forbidden from acting as authenticity labels
FORBIDDEN_SENTIMENT_VALUES = {
    "positive",
    "negative",
    "neutral",
    "pos",
    "neg",
    "neu",
    "mixed",
    "very positive",
    "very negative",
}

ALLOWED_EXTENSIONS = {".csv"}
MAX_CSV_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_BATCH_ROWS = 50000


def normalize_col_name(col: str) -> str:
    """Normalize a column header for flexible matching."""
    return re.sub(r"[^a-z0-9_]+", "_", str(col).strip().lower()).strip("_")


def read_csv_safely(file_path: Path) -> pd.DataFrame:
    """Read a CSV file safely with encoding fallbacks (UTF-8, UTF-8-SIG, Latin-1)."""
    suffix = Path(file_path).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{suffix or 'unknown'}'. Please upload a .csv file."
        )

    last_error = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            if df.empty or len(df.columns) == 0:
                raise ValueError("The uploaded CSV file is empty.")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file contains no data.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse CSV file: {exc}") from exc

    raise ValueError(f"Could not decode CSV file text encoding: {last_error}")


def detect_review_column(df: pd.DataFrame) -> tuple[str | None, list[str]]:
    """
    Detect the most likely review text column from a DataFrame.
    Returns (selected_column, all_text_like_columns).
    """
    norm_map = {normalize_col_name(col): col for col in df.columns}
    text_columns = [
        col for col in df.columns if df[col].dtype == "object" or str(df[col].dtype) in ("str", "string")
    ]

    # Exact candidate match first
    for candidate in REVIEW_TEXT_CANDIDATES:
        if candidate in norm_map:
            col_name = norm_map[candidate]
            return col_name, text_columns

    # Partial substring match fallback (e.g., "customer_review_text")
    for candidate in ("review_text", "review", "comment", "feedback", "text", "content"):
        for norm_name, orig_name in norm_map.items():
            if candidate in norm_name and orig_name in text_columns:
                return orig_name, text_columns

    return None, text_columns


def detect_label_and_sentiment_columns(df: pd.DataFrame) -> dict:
    """
    Inspect columns to identify:
    - Real authenticity label column (only when values explicitly represent fake/genuine)
    - Sentiment/rating columns (flagged clearly as NOT authenticity labels)
    """
    norm_map = {normalize_col_name(col): col for col in df.columns}
    sentiment_columns = []
    authenticity_col = None
    label_mapping_used = {}
    label_value_counts = {}

    # Flag sentiment / rating columns explicitly
    for norm_name, orig_name in norm_map.items():
        if norm_name in SENTIMENT_COL_NAMES:
            sentiment_columns.append(orig_name)
            continue

        # Also check if a column contains sentiment strings like positive/negative
        if df[orig_name].dtype == "object" or str(df[orig_name].dtype) in ("str", "string"):
            sample_vals = {
                str(v).strip().lower() for v in df[orig_name].dropna().unique()[:20]
            }
            if sample_vals and sample_vals.issubset(FORBIDDEN_SENTIMENT_VALUES):
                sentiment_columns.append(orig_name)

    # Search for a genuine authenticity label column
    for candidate in AUTHENTICITY_COL_CANDIDATES:
        if candidate not in norm_map:
            continue
        orig_name = norm_map[candidate]
        if orig_name in sentiment_columns:
            continue

        non_null = df[orig_name].dropna()
        if non_null.empty:
            continue
        unique_vals = [str(v).strip() for v in non_null.unique()]
        if len(unique_vals) > 10:
            continue

        lower_vals = [v.lower() for v in unique_vals]

        # Reject sentiment values outright
        if any(v in FORBIDDEN_SENTIMENT_VALUES for v in lower_vals):
            if orig_name not in sentiment_columns:
                sentiment_columns.append(orig_name)
            continue

        # Check explicit string mappings first
        mapping = {}
        valid = True
        for orig_v, low_v in zip(unique_vals, lower_vals):
            mapped = AUTHENTICITY_VALUE_MAP.get(low_v)
            if mapped in ("CG", "OR"):
                mapping[orig_v] = mapped
            elif low_v in ("1", "0") and candidate in (
                "is_fake",
                "fake",
                "fraudulent",
                "is_deceptive",
                "spam",
                "is_spam",
            ):
                mapping[orig_v] = "CG" if low_v == "1" else "OR"
            else:
                valid = False
                break

        if valid and mapping and set(mapping.values()).issubset({"CG", "OR"}):
            authenticity_col = orig_name
            label_mapping_used = mapping
            counts = df[orig_name].value_counts(dropna=False).to_dict()
            label_value_counts = {str(k): int(v) for k, v in counts.items()}
            break

    return {
        "has_authenticity_labels": authenticity_col is not None,
        "authenticity_column": authenticity_col,
        "label_mapping": label_mapping_used,
        "label_value_counts": label_value_counts,
        "sentiment_columns": sorted(set(sentiment_columns)),
    }


def map_authenticity_labels(series: pd.Series, mapping: dict) -> list[str | None]:
    """Map raw verified authenticity labels to 'CG' / 'OR' (or None if missing)."""
    out = []
    for val in series:
        if pd.isna(val):
            out.append(None)
        else:
            out.append(mapping.get(str(val).strip()))
    return out


def assess_domain_compatibility(
    df: pd.DataFrame,
    review_col: str | None,
    avg_words: float,
    label_info: dict,
) -> dict:
    """
    Provide an honest compatibility check against the original model
    (trained on short Amazon product reviews: CG vs OR).
    """
    cols_lower = {normalize_col_name(c) for c in df.columns}
    warnings_list = []
    domain_guess = "General / Unknown"
    compatibility = "Compatible (Verify Separately)"

    if "hotel" in cols_lower or ("source" in cols_lower and "deceptive" in cols_lower):
        domain_guess = "Hotel Reviews (Human-written Deceptive vs Truthful)"
        compatibility = "Low Cross-Domain Compatibility"
        warnings_list.append(
            "Domain mismatch detected: this looks like a hotel review dataset, whereas "
            "fraudulent_review_model.pkl was trained on Amazon product reviews (CG vs OR)."
        )
        warnings_list.append(
            "Deceptive human-written reviews (e.g., MTurk) differ stylistically from "
            "computer-generated product reviews. Treat predictions as experimental and evaluate separately."
        )
    elif {"category", "rating", "label", "text_"}.issubset(cols_lower):
        domain_guess = "Amazon Product Reviews (Original Training Format)"
        compatibility = "High Compatibility (Original Training Schema)"
        warnings_list.append(
            "This file matches the original MiniProject.ipynb dataset format. "
            "Remember that testing on rows used during training will inflate accuracy."
        )
    else:
        if avg_words > 110:
            warnings_list.append(
                f"Average review length ({avg_words:.1f} words) is much longer than the original "
                "training dataset median (~39 words). Accuracy may differ on longer reviews."
            )
        warnings_list.append(
            "Predictions come from your original product-review model (85.39% on its own test set). "
            "Do not assume the same accuracy on new or external datasets without separate evaluation."
        )

    if not label_info["has_authenticity_labels"]:
        warnings_list.append(
            "No verified fake/genuine authenticity label column was found. "
            "Predictions on this dataset cannot be scored for real-world accuracy."
        )

    if label_info["sentiment_columns"]:
        joined = ", ".join(label_info["sentiment_columns"])
        warnings_list.append(
            f"Sentiment/rating column(s) detected ({joined}). These describe opinion tone or star "
            "ratings — they are NOT fake/genuine labels and are never used as ground truth."
        )

    return {
        "domain_guess": domain_guess,
        "compatibility": compatibility,
        "warnings": warnings_list,
    }


def inspect_dataset(file_path: Path, display_name: str | None = None) -> dict:
    """Inspect a CSV dataset completely without altering it."""
    path = Path(file_path)
    df = read_csv_safely(path)

    review_col, text_candidates = detect_review_column(df)
    label_info = detect_label_and_sentiment_columns(df)

    missing_values = {str(col): int(count) for col, count in df.isnull().sum().items()}
    total_missing = int(sum(missing_values.values()))
    duplicates = int(df.duplicated().sum())

    empty_after_clean = 0
    avg_words = 0.0
    median_words = 0.0
    if review_col is not None:
        cleaned_series = df[review_col].fillna("").apply(clean_text)
        empty_after_clean = int((cleaned_series == "").sum())
        lengths = cleaned_series.str.split().str.len()
        avg_words = float(lengths.mean()) if len(lengths) else 0.0
        median_words = float(lengths.median()) if len(lengths) else 0.0

    compat = assess_domain_compatibility(df, review_col, avg_words, label_info)

    sample_rows = []
    for _, row in df.head(3).iterrows():
        sample = {}
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                sample[str(col)] = None
            else:
                text_val = str(val)
                sample[str(col)] = text_val[:180] + ("..." if len(text_val) > 180 else "")
        sample_rows.append(sample)

    return {
        "file_name": display_name or path.name,
        "file_format": path.suffix.lower().lstrip(".").upper(),
        "file_size_bytes": int(path.stat().st_size),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "dtypes": {str(c): str(dt) for c, dt in df.dtypes.items()},
        "review_column": review_col,
        "text_column_candidates": text_candidates,
        "missing_values": missing_values,
        "total_missing": total_missing,
        "duplicate_rows": duplicates,
        "empty_after_clean": empty_after_clean,
        "avg_words": round(avg_words, 1),
        "median_words": round(median_words, 1),
        "has_authenticity_labels": label_info["has_authenticity_labels"],
        "authenticity_column": label_info["authenticity_column"],
        "label_mapping": label_info["label_mapping"],
        "label_value_counts": label_info["label_value_counts"],
        "sentiment_columns": label_info["sentiment_columns"],
        "domain_guess": compat["domain_guess"],
        "compatibility": compat["compatibility"],
        "warnings": compat["warnings"],
        "sample_rows": sample_rows,
    }
