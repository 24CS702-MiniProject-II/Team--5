"""
SQLite Database Service for HONEST_REVIEWER.

Stores users (with Werkzeug password hashes only), single-review prediction
history, CSV batch analysis jobs, batch row results, and dataset catalog metadata.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "honest_reviewer.db"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    """Open a SQLite connection with row factory and foreign keys enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database tables if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                review_text TEXT NOT NULL,
                cleaned_text TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                raw_label TEXT NOT NULL,
                is_fake INTEGER NOT NULL,
                confidence REAL NOT NULL,
                fake_probability REAL NOT NULL,
                genuine_probability REAL NOT NULL,
                matched_vocab_count INTEGER NOT NULL DEFAULT 0,
                top_signals_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS batch_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                dataset_name TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                review_column TEXT NOT NULL,
                authenticity_column TEXT,
                has_authenticity_labels INTEGER NOT NULL DEFAULT 0,
                sentiment_columns_json TEXT NOT NULL DEFAULT '[]',
                total_rows INTEGER NOT NULL,
                analyzed_reviews INTEGER NOT NULL,
                skipped_reviews INTEGER NOT NULL,
                fake_count INTEGER NOT NULL,
                genuine_count INTEGER NOT NULL,
                fake_percentage REAL NOT NULL,
                genuine_percentage REAL NOT NULL,
                avg_confidence REAL NOT NULL,
                evaluation_json TEXT,
                warnings_json TEXT NOT NULL DEFAULT '[]',
                domain_guess TEXT,
                compatibility TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS batch_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_job_id INTEGER NOT NULL,
                row_index INTEGER NOT NULL,
                original_text TEXT NOT NULL,
                cleaned_text TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                raw_prediction TEXT,
                is_fake INTEGER,
                confidence REAL,
                fake_probability REAL,
                genuine_probability REAL,
                true_label TEXT,
                top_signals_json TEXT NOT NULL DEFAULT '[]',
                FOREIGN KEY (batch_job_id) REFERENCES batch_jobs (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                name TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                source_type TEXT NOT NULL,
                is_protected INTEGER NOT NULL DEFAULT 0,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                review_column TEXT,
                has_authenticity_labels INTEGER NOT NULL DEFAULT 0,
                authenticity_column TEXT,
                sentiment_columns_json TEXT NOT NULL DEFAULT '[]',
                total_missing INTEGER NOT NULL DEFAULT 0,
                duplicate_rows INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_batch_jobs_user ON batch_jobs(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_batch_results_job ON batch_results(batch_job_id, row_index);
            """
        )


def json_dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def json_loads(raw: str | None, fallback=None):
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback
