"""
HONEST_REVIEWER – AI-Powered Fake Review Detection System
Flask Backend Application

Reuses the original pre-trained model (`fraudulent_review_model.pkl`) without
modifying or retraining it, and applies the exact same `clean_text()`
preprocessing from `MiniProject.ipynb`.
"""

from functools import wraps
import os
from pathlib import Path
import re
import secrets
import uuid

from flask import Flask, jsonify, render_template, request, send_file, session
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from services.database import get_connection, init_db, json_dumps, json_loads, utc_now_iso
from services.dataset_manager import (
    ALLOWED_EXTENSIONS,
    MAX_BATCH_ROWS,
    MAX_CSV_BYTES,
    inspect_dataset,
    map_authenticity_labels,
    read_csv_safely,
)
from services.ml_engine import MAX_REVIEW_LENGTH, HonestReviewerModel
from services.report_generator import generate_csv_report, generate_pdf_report

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
SAMPLE_DATASETS_DIR = BASE_DIR / "sample_datasets"
UPLOADS_DIR = BASE_DIR / "uploads"
SECRET_FILE = BASE_DIR / ".flask_secret"

# Ensure folders exist without touching original files
DATASETS_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)


def load_or_create_secret_key() -> str:
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    if SECRET_FILE.exists():
        stored = SECRET_FILE.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = secrets.token_hex(32)
    SECRET_FILE.write_text(generated, encoding="utf-8")
    return generated


app = Flask(__name__)
app.config["SECRET_KEY"] = load_or_create_secret_key()
app.config["MAX_CONTENT_LENGTH"] = MAX_CSV_BYTES
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Initialize SQLite database & load original model once at startup
init_db()
ml_model = HonestReviewerModel()


def register_builtin_datasets() -> None:
    """
    Register existing datasets in SQLite without modifying or moving originals.
    - `sample_datasets/fake reviews dataset.csv`: marked protected original training dataset
    - `datasets/*.csv`: additional Kaggle datasets (e.g., deceptive-opinion.csv)
    """
    candidates = []

    orig_training = SAMPLE_DATASETS_DIR / "fake reviews dataset.csv"
    if orig_training.exists():
        candidates.append((orig_training, "original_training", 1))

    for csv_path in sorted(DATASETS_DIR.glob("*.csv")):
        candidates.append((csv_path, "project_dataset", 1))

    with get_connection() as conn:
        for path, source_type, is_protected in candidates:
            rel_path = str(path.relative_to(BASE_DIR)).replace("\\", "/")
            existing = conn.execute(
                "SELECT id FROM datasets WHERE file_path = ?",
                (rel_path,),
            ).fetchone()
            if existing:
                continue

            try:
                info = inspect_dataset(path)
                conn.execute(
                    """
                    INSERT INTO datasets (
                        user_id, name, file_path, source_type, is_protected,
                        row_count, column_count, review_column,
                        has_authenticity_labels, authenticity_column,
                        sentiment_columns_json, total_missing, duplicate_rows,
                        metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        None,
                        info["file_name"],
                        rel_path,
                        source_type,
                        is_protected,
                        info["row_count"],
                        info["column_count"],
                        info["review_column"],
                        1 if info["has_authenticity_labels"] else 0,
                        info["authenticity_column"],
                        json_dumps(info["sentiment_columns"]),
                        info["total_missing"],
                        info["duplicate_rows"],
                        json_dumps(info),
                        utc_now_iso(),
                    ),
                )
            except Exception as exc:
                print(f"[Warning] Could not register dataset {rel_path}: {exc}")


register_builtin_datasets()


def current_user() -> dict | None:
    user_id = session.get("user_id")
    if not user_id:
        return None
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user = current_user()
        if not user:
            return jsonify({"error": "Please sign in to access this feature."}), 401
        return fn(*args, **kwargs)

    return wrapper


def is_valid_email(email: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email))


def format_batch_job(row) -> dict:
    item = dict(row)
    item["has_authenticity_labels"] = bool(item.get("has_authenticity_labels"))
    item["sentiment_columns"] = json_loads(item.pop("sentiment_columns_json", "[]"), [])
    item["evaluation"] = json_loads(item.pop("evaluation_json", None), None)
    item["warnings"] = json_loads(item.pop("warnings_json", "[]"), [])
    item.pop("stored_filename", None)  # Keep internal disk filename private
    return item


def format_batch_row(row) -> dict:
    item = dict(row)
    item["is_fake"] = None if item["is_fake"] is None else bool(item["is_fake"])
    item["top_signals"] = json_loads(item.pop("top_signals_json", "[]"), [])
    return item


def run_and_store_batch(
    user_id: int,
    file_path: Path,
    dataset_name: str,
    stored_filename: str,
) -> dict:
    """Inspect CSV, run existing ML model on review column, persist job & rows in SQLite."""
    info = inspect_dataset(file_path, display_name=dataset_name)
    review_col = info["review_column"]
    if not review_col:
        available = ", ".join(info["columns"])
        raise ValueError(
            f"Could not find a review text column in '{dataset_name}'. "
            f"Available columns: {available}. "
            "Rename your review column to one of: text, review, review_text, comment, content, or feedback."
        )

    df = read_csv_safely(file_path)
    if len(df) > MAX_BATCH_ROWS:
        raise ValueError(
            f"Dataset has {len(df):,} rows, which exceeds the {MAX_BATCH_ROWS:,}-row batch limit."
        )

    raw_reviews = df[review_col].tolist()
    true_labels = None
    if info["has_authenticity_labels"] and info["authenticity_column"]:
        true_labels = map_authenticity_labels(
            df[info["authenticity_column"]],
            info["label_mapping"],
        )

    batch_output = ml_model.predict_batch(raw_reviews, true_labels=true_labels)
    summary = batch_output["summary"]
    evaluation = batch_output["evaluation"]
    rows = batch_output["rows"]

    created_at = utc_now_iso()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO batch_jobs (
                user_id, dataset_name, stored_filename, review_column,
                authenticity_column, has_authenticity_labels, sentiment_columns_json,
                total_rows, analyzed_reviews, skipped_reviews,
                fake_count, genuine_count, fake_percentage, genuine_percentage,
                avg_confidence, evaluation_json, warnings_json,
                domain_guess, compatibility, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                dataset_name,
                stored_filename,
                review_col,
                info["authenticity_column"],
                1 if info["has_authenticity_labels"] else 0,
                json_dumps(info["sentiment_columns"]),
                summary["total_rows"],
                summary["analyzed_reviews"],
                summary["skipped_reviews"],
                summary["fake_count"],
                summary["genuine_count"],
                summary["fake_percentage"],
                summary["genuine_percentage"],
                summary["avg_confidence"],
                json_dumps(evaluation) if evaluation else None,
                json_dumps(info["warnings"]),
                info["domain_guess"],
                info["compatibility"],
                created_at,
            ),
        )
        job_id = cursor.lastrowid

        conn.executemany(
            """
            INSERT INTO batch_results (
                batch_job_id, row_index, original_text, cleaned_text,
                predicted_label, raw_prediction, is_fake,
                confidence, fake_probability, genuine_probability,
                true_label, top_signals_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    job_id,
                    r["row_index"],
                    r["original_text"],
                    r["cleaned_text"],
                    r["predicted_label"],
                    r["raw_prediction"],
                    None if r["is_fake"] is None else (1 if r["is_fake"] else 0),
                    r["confidence"],
                    r["fake_probability"],
                    r["genuine_probability"],
                    r["true_label"],
                    json_dumps(r["top_signals"]),
                )
                for r in rows
            ],
        )

        job_row = conn.execute("SELECT * FROM batch_jobs WHERE id = ?", (job_id,)).fetchone()

    return {
        "job": format_batch_job(job_row),
        "rows_preview": rows[:50],
        "total_results": len(rows),
    }


def validate_uploaded_csv(file_storage) -> tuple[Path, str, str]:
    """Validate uploaded CSV extension & non-empty filename, save safely under UPLOADS_DIR."""
    if not file_storage or not file_storage.filename:
        raise ValueError("Please choose a CSV file to upload.")

    original_name = Path(file_storage.filename).name
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{suffix or 'unknown'}'. Only .csv files are accepted."
        )

    safe_base = secure_filename(original_name) or "uploaded_reviews.csv"
    stored_name = f"{uuid.uuid4().hex}_{safe_base}"
    dest_path = UPLOADS_DIR / stored_name
    file_storage.save(dest_path)

    if dest_path.stat().st_size == 0:
        dest_path.unlink(missing_ok=True)
        raise ValueError("The uploaded CSV file is empty (0 bytes).")

    return dest_path, original_name, stored_name


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def file_too_large(_error):
    return (
        jsonify(
            {
                "error": (
                    f"File is too large. Maximum allowed CSV upload size is "
                    f"{MAX_CSV_BYTES // (1024 * 1024)} MB."
                )
            }
        ),
        413,
    )


# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Health & Model Metadata API
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(ml_model.metadata())


# ---------------------------------------------------------------------------
# Authentication APIs (Secure Werkzeug Password Hashing)
# ---------------------------------------------------------------------------

@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    user = current_user()
    return jsonify({"authenticated": user is not None, "user": user})


@app.route("/api/auth/register", methods=["POST"])
def auth_register():
    payload = request.get_json(silent=True) or {}
    full_name = str(payload.get("full_name", "")).strip()
    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))

    if len(full_name) < 2:
        return jsonify({"error": "Please enter your full name (at least 2 characters)."}), 400
    if not is_valid_email(email):
        return jsonify({"error": "Please enter a valid email address."}), 400
    if len(password) < 8:
        return jsonify({"error": "Password must be at least 8 characters long."}), 400

    pw_hash = generate_password_hash(password)
    created_at = utc_now_iso()

    try:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (full_name, email, pw_hash, created_at),
            )
            user_id = cursor.lastrowid
    except Exception:
        return jsonify({"error": "An account with that email already exists."}), 409

    session["user_id"] = user_id
    return (
        jsonify(
            {
                "message": "Account created successfully.",
                "user": {
                    "id": user_id,
                    "full_name": full_name,
                    "email": email,
                    "created_at": created_at,
                },
            }
        ),
        201,
    )


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    payload = request.get_json(silent=True) or {}
    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))

    if not email or not password:
        return jsonify({"error": "Please enter both email and password."}), 400

    with get_connection() as conn:
        row = conn.execute(
            "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    if not row or not check_password_hash(row["password_hash"], password):
        return jsonify({"error": "Invalid email or password."}), 401

    session.clear()
    session["user_id"] = row["id"]

    return jsonify(
        {
            "message": "Signed in successfully.",
            "user": {
                "id": row["id"],
                "full_name": row["full_name"],
                "email": row["email"],
                "created_at": row["created_at"],
            },
        }
    )


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    session.clear()
    return jsonify({"message": "Signed out successfully."})


# ---------------------------------------------------------------------------
# Single Review Prediction API (Works for Guests; Saves to SQLite for Users)
# ---------------------------------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid request. Please send JSON with a 'review' field."}), 400

    raw_review = payload.get("review", "")
    if not isinstance(raw_review, str):
        return jsonify({"error": "Review text must be a string."}), 400

    raw_review = raw_review.strip()
    if not raw_review:
        return jsonify({"error": "Please enter a product review before clicking Check Review."}), 400

    if len(raw_review) > MAX_REVIEW_LENGTH:
        return (
            jsonify(
                {
                    "error": (
                        f"Review is too long ({len(raw_review):,} characters). "
                        f"Please keep it under {MAX_REVIEW_LENGTH:,} characters."
                    )
                }
            ),
            400,
        )

    try:
        result = ml_model.predict_single(raw_review)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    user = current_user()
    saved_id = None
    if user:
        signals = [
            f"{s['term']} ({'+' if s['impact'] > 0 else '-'}{abs(s['impact']):.2f})"
            for s in (
                result["explanation"]["fake_signals"][:2]
                + result["explanation"]["genuine_signals"][:2]
            )
        ]
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    user_id, review_text, cleaned_text, predicted_label,
                    raw_label, is_fake, confidence, fake_probability,
                    genuine_probability, matched_vocab_count, top_signals_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user["id"],
                    raw_review,
                    result["cleaned_text"],
                    result["label"],
                    result["raw_label"],
                    1 if result["is_fake"] else 0,
                    result["confidence"],
                    result["probabilities"]["fake"],
                    result["probabilities"]["genuine"],
                    result["matched_vocab_count"],
                    json_dumps(signals),
                    utc_now_iso(),
                ),
            )
            saved_id = cursor.lastrowid

    result["saved_to_history"] = saved_id is not None
    result["history_id"] = saved_id
    return jsonify(result)


# ---------------------------------------------------------------------------
# Analytics Dashboard API
# ---------------------------------------------------------------------------

@app.route("/api/dashboard", methods=["GET"])
def dashboard():
    user = current_user()
    with get_connection() as conn:
        dataset_count = conn.execute("SELECT COUNT(*) AS c FROM datasets").fetchone()["c"]

        if user:
            pred_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN is_fake = 1 THEN 1 ELSE 0 END) AS fake_count,
                    SUM(CASE WHEN is_fake = 0 THEN 1 ELSE 0 END) AS genuine_count,
                    AVG(confidence) AS avg_conf
                FROM predictions
                WHERE user_id = ?
                """,
                (user["id"],),
            ).fetchone()

            batch_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS jobs,
                    COALESCE(SUM(analyzed_reviews), 0) AS total_analyzed,
                    COALESCE(SUM(fake_count), 0) AS fake_count,
                    COALESCE(SUM(genuine_count), 0) AS genuine_count
                FROM batch_jobs
                WHERE user_id = ?
                """,
                (user["id"],),
            ).fetchone()

            recent_preds = conn.execute(
                """
                SELECT id, review_text, predicted_label, is_fake, confidence, created_at
                FROM predictions
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 6
                """,
                (user["id"],),
            ).fetchall()

            recent_jobs = conn.execute(
                """
                SELECT * FROM batch_jobs
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 5
                """,
                (user["id"],),
            ).fetchall()
        else:
            pred_stats = {"total": 0, "fake_count": 0, "genuine_count": 0, "avg_conf": 0.0}
            batch_stats = {"jobs": 0, "total_analyzed": 0, "fake_count": 0, "genuine_count": 0}
            recent_preds = []
            recent_jobs = []

    single_total = int(pred_stats["total"] or 0)
    single_fake = int(pred_stats["fake_count"] or 0)
    single_genuine = int(pred_stats["genuine_count"] or 0)

    batch_total = int(batch_stats["total_analyzed"] or 0)
    batch_fake = int(batch_stats["fake_count"] or 0)
    batch_genuine = int(batch_stats["genuine_count"] or 0)

    combined_total = single_total + batch_total
    combined_fake = single_fake + batch_fake
    combined_genuine = single_genuine + batch_genuine

    return jsonify(
        {
            "authenticated": user is not None,
            "model": ml_model.metadata(),
            "stats": {
                "single_checks": single_total,
                "single_fake": single_fake,
                "single_genuine": single_genuine,
                "single_avg_confidence": round(float(pred_stats["avg_conf"] or 0.0), 2),
                "batch_jobs": int(batch_stats["jobs"] or 0),
                "batch_reviews_analyzed": batch_total,
                "combined_total": combined_total,
                "combined_fake": combined_fake,
                "combined_genuine": combined_genuine,
                "datasets_count": int(dataset_count),
            },
            "recent_predictions": [
                {
                    "id": r["id"],
                    "review_text": r["review_text"],
                    "predicted_label": r["predicted_label"],
                    "is_fake": bool(r["is_fake"]),
                    "confidence": r["confidence"],
                    "created_at": r["created_at"],
                }
                for r in recent_preds
            ],
            "recent_jobs": [format_batch_job(j) for j in recent_jobs],
        }
    )


# ---------------------------------------------------------------------------
# Review History API (Per-user SQLite records)
# ---------------------------------------------------------------------------

@app.route("/api/history", methods=["GET"])
@login_required
def get_history():
    user = current_user()
    label_filter = request.args.get("label", "all").lower()
    search_query = request.args.get("q", "").strip()

    sql = "SELECT * FROM predictions WHERE user_id = ?"
    params: list = [user["id"]]

    if label_filter == "fake":
        sql += " AND is_fake = 1"
    elif label_filter == "genuine":
        sql += " AND is_fake = 0"

    if search_query:
        sql += " AND review_text LIKE ?"
        params.append(f"%{search_query}%")

    sql += " ORDER BY id DESC LIMIT 200"

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    items = []
    for r in rows:
        items.append(
            {
                "id": r["id"],
                "review_text": r["review_text"],
                "cleaned_text": r["cleaned_text"],
                "predicted_label": r["predicted_label"],
                "raw_label": r["raw_label"],
                "is_fake": bool(r["is_fake"]),
                "confidence": r["confidence"],
                "fake_probability": r["fake_probability"],
                "genuine_probability": r["genuine_probability"],
                "matched_vocab_count": r["matched_vocab_count"],
                "top_signals": json_loads(r["top_signals_json"], []),
                "created_at": r["created_at"],
            }
        )

    return jsonify({"items": items, "count": len(items)})


@app.route("/api/history/<int:item_id>", methods=["DELETE"])
@login_required
def delete_history_item(item_id: int):
    user = current_user()
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?",
            (item_id, user["id"]),
        )
        if cursor.rowcount == 0:
            return jsonify({"error": "History record not found."}), 404
    return jsonify({"message": "Record deleted."})


@app.route("/api/history", methods=["DELETE"])
@login_required
def clear_history():
    user = current_user()
    with get_connection() as conn:
        conn.execute("DELETE FROM predictions WHERE user_id = ?", (user["id"],))
    return jsonify({"message": "Review history cleared."})


# ---------------------------------------------------------------------------
# Dataset Management APIs
# ---------------------------------------------------------------------------

@app.route("/api/datasets", methods=["GET"])
def list_datasets():
    user = current_user()
    with get_connection() as conn:
        if user:
            rows = conn.execute(
                """
                SELECT * FROM datasets
                WHERE user_id IS NULL OR user_id = ?
                ORDER BY is_protected DESC, id ASC
                """,
                (user["id"],),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM datasets
                WHERE user_id IS NULL
                ORDER BY is_protected DESC, id ASC
                """
            ).fetchall()

    items = []
    for r in rows:
        meta = json_loads(r["metadata_json"], {})
        items.append(
            {
                "id": r["id"],
                "name": r["name"],
                "file_path": r["file_path"],
                "source_type": r["source_type"],
                "is_protected": bool(r["is_protected"]),
                "row_count": r["row_count"],
                "column_count": r["column_count"],
                "review_column": r["review_column"],
                "has_authenticity_labels": bool(r["has_authenticity_labels"]),
                "authenticity_column": r["authenticity_column"],
                "sentiment_columns": json_loads(r["sentiment_columns_json"], []),
                "total_missing": r["total_missing"],
                "duplicate_rows": r["duplicate_rows"],
                "metadata": meta,
                "created_at": r["created_at"],
            }
        )

    return jsonify({"datasets": items})


@app.route("/api/datasets/upload", methods=["POST"])
@login_required
def upload_dataset():
    user = current_user()
    file_storage = request.files.get("file")

    try:
        temp_path, original_name, stored_name = validate_uploaded_csv(file_storage)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    dest_path = DATASETS_DIR / stored_name
    temp_path.replace(dest_path)

    try:
        info = inspect_dataset(dest_path, display_name=original_name)
    except ValueError as exc:
        dest_path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400

    rel_path = str(dest_path.relative_to(BASE_DIR)).replace("\\", "/")
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO datasets (
                user_id, name, file_path, source_type, is_protected,
                row_count, column_count, review_column,
                has_authenticity_labels, authenticity_column,
                sentiment_columns_json, total_missing, duplicate_rows,
                metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                original_name,
                rel_path,
                "user_dataset",
                0,
                info["row_count"],
                info["column_count"],
                info["review_column"],
                1 if info["has_authenticity_labels"] else 0,
                info["authenticity_column"],
                json_dumps(info["sentiment_columns"]),
                info["total_missing"],
                info["duplicate_rows"],
                json_dumps(info),
                utc_now_iso(),
            ),
        )
        dataset_id = cursor.lastrowid

    return jsonify({"message": "Dataset uploaded and inspected.", "dataset_id": dataset_id, "info": info}), 201


@app.route("/api/datasets/<int:dataset_id>/analyze", methods=["POST"])
@login_required
def analyze_managed_dataset(dataset_id: int):
    user = current_user()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM datasets WHERE id = ? AND (user_id IS NULL OR user_id = ?)",
            (dataset_id, user["id"]),
        ).fetchone()

    if not row:
        return jsonify({"error": "Dataset not found."}), 404

    if row["source_type"] == "original_training":
        return (
            jsonify(
                {
                    "error": (
                        "This is the original training dataset used to train your model. "
                        "Running batch detection on it would give artificially inflated results. "
                        "Upload a new CSV or analyze deceptive-opinion.csv instead."
                    )
                }
            ),
            400,
        )

    abs_path = BASE_DIR / row["file_path"]
    if not abs_path.exists():
        return jsonify({"error": "Dataset file is missing on disk."}), 404

    try:
        output = run_and_store_batch(
            user_id=user["id"],
            file_path=abs_path,
            dataset_name=row["name"],
            stored_filename=abs_path.name,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(output), 201


@app.route("/api/datasets/<int:dataset_id>", methods=["DELETE"])
@login_required
def delete_dataset(dataset_id: int):
    user = current_user()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM datasets WHERE id = ?",
            (dataset_id,),
        ).fetchone()
        if not row:
            return jsonify({"error": "Dataset not found."}), 404
        if row["is_protected"]:
            return jsonify({"error": "Protected project datasets cannot be deleted."}), 403
        if row["user_id"] != user["id"]:
            return jsonify({"error": "You can only delete datasets you uploaded."}), 403

        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

    abs_path = BASE_DIR / row["file_path"]
    if abs_path.exists() and DATASETS_DIR in abs_path.parents:
        abs_path.unlink(missing_ok=True)

    return jsonify({"message": "Dataset removed."})


# ---------------------------------------------------------------------------
# CSV Batch Detection & Reports APIs
# ---------------------------------------------------------------------------

@app.route("/api/batch/upload", methods=["POST"])
@login_required
def batch_upload():
    user = current_user()
    file_storage = request.files.get("file")

    try:
        dest_path, original_name, stored_name = validate_uploaded_csv(file_storage)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        output = run_and_store_batch(
            user_id=user["id"],
            file_path=dest_path,
            dataset_name=original_name,
            stored_filename=stored_name,
        )
    except ValueError as exc:
        dest_path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400
    except Exception:
        dest_path.unlink(missing_ok=True)
        return jsonify({"error": "An error occurred while analyzing the CSV file."}), 500

    return jsonify(output), 201


@app.route("/api/batch/jobs", methods=["GET"])
@login_required
def list_batch_jobs():
    user = current_user()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM batch_jobs WHERE user_id = ? ORDER BY id DESC LIMIT 50",
            (user["id"],),
        ).fetchall()
    return jsonify({"jobs": [format_batch_job(r) for r in rows]})


@app.route("/api/batch/jobs/<int:job_id>", methods=["GET"])
@login_required
def get_batch_job(job_id: int):
    user = current_user()
    label_filter = request.args.get("label", "all").lower()
    search_query = request.args.get("q", "").strip()
    page = max(1, int(request.args.get("page", 1)))
    per_page = min(100, max(10, int(request.args.get("per_page", 25))))
    offset = (page - 1) * per_page

    with get_connection() as conn:
        job_row = conn.execute(
            "SELECT * FROM batch_jobs WHERE id = ? AND user_id = ?",
            (job_id, user["id"]),
        ).fetchone()
        if not job_row:
            return jsonify({"error": "Batch report not found."}), 404

        where = "batch_job_id = ?"
        params: list = [job_id]
        if label_filter == "fake":
            where += " AND is_fake = 1"
        elif label_filter == "genuine":
            where += " AND is_fake = 0"
        elif label_filter == "skipped":
            where += " AND is_fake IS NULL"

        if search_query:
            where += " AND original_text LIKE ?"
            params.append(f"%{search_query}%")

        total_filtered = conn.execute(
            f"SELECT COUNT(*) AS c FROM batch_results WHERE {where}",
            params,
        ).fetchone()["c"]

        result_rows = conn.execute(
            f"SELECT * FROM batch_results WHERE {where} ORDER BY row_index ASC LIMIT ? OFFSET ?",
            params + [per_page, offset],
        ).fetchall()

    return jsonify(
        {
            "job": format_batch_job(job_row),
            "rows": [format_batch_row(r) for r in result_rows],
            "pagination": {
                "page": page,
                "per_page": per_page,
                "total": int(total_filtered),
                "total_pages": max(1, (int(total_filtered) + per_page - 1) // per_page),
            },
        }
    )


@app.route("/api/batch/jobs/<int:job_id>", methods=["DELETE"])
@login_required
def delete_batch_job(job_id: int):
    user = current_user()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT stored_filename FROM batch_jobs WHERE id = ? AND user_id = ?",
            (job_id, user["id"]),
        ).fetchone()
        if not row:
            return jsonify({"error": "Batch report not found."}), 404
        conn.execute("DELETE FROM batch_jobs WHERE id = ? AND user_id = ?", (job_id, user["id"]))

    stored_path = UPLOADS_DIR / row["stored_filename"]
    if stored_path.exists() and UPLOADS_DIR in stored_path.parents:
        stored_path.unlink(missing_ok=True)

    return jsonify({"message": "Batch report deleted."})


@app.route("/api/batch/jobs/<int:job_id>/download/<string:fmt>", methods=["GET"])
@login_required
def download_batch_report(job_id: int, fmt: str):
    user = current_user()
    fmt = fmt.lower()
    if fmt not in ("csv", "pdf"):
        return jsonify({"error": "Unsupported report format. Choose 'csv' or 'pdf'."}), 400

    with get_connection() as conn:
        job_row = conn.execute(
            "SELECT * FROM batch_jobs WHERE id = ? AND user_id = ?",
            (job_id, user["id"]),
        ).fetchone()
        if not job_row:
            return jsonify({"error": "Batch report not found."}), 404

        result_rows = conn.execute(
            "SELECT * FROM batch_results WHERE batch_job_id = ? ORDER BY row_index ASC",
            (job_id,),
        ).fetchall()

    job = format_batch_job(job_row)
    rows = [format_batch_row(r) for r in result_rows]
    stem = secure_filename(Path(job["dataset_name"]).stem) or f"report_{job_id}"

    if fmt == "csv":
        stream = generate_csv_report(job, rows)
        return send_file(
            stream,
            mimetype="text/csv; charset=utf-8",
            as_attachment=True,
            download_name=f"HONEST_REVIEWER_{stem}_report.csv",
        )

    stream = generate_pdf_report(job, rows)
    return send_file(
        stream,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"HONEST_REVIEWER_{stem}_report.pdf",
    )


if __name__ == "__main__":
    print("Starting HONEST_REVIEWER – AI-Powered Fake Review Detection System...")
    print("Model loaded:", ml_model.model_path.name)
    print("Open your browser at: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
