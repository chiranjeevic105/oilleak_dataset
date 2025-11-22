import sqlite3
import os
import config


def init_db():
    """Initialize or update the database structure."""
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    with sqlite3.connect(config.DB_PATH) as conn:
        cursor = conn.cursor()
        # Create table if not exists
        cursor.execute('''CREATE TABLE IF NOT EXISTS detections (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                            percent REAL,
                            image_path TEXT
                        )''')
        # Try adding the 'percent' column if missing
        try:
            cursor.execute("ALTER TABLE detections ADD COLUMN percent REAL")
        except sqlite3.OperationalError:
            pass  # Column already exists
        conn.commit()
    print(f"[INFO] Database initialized or updated at {config.DB_PATH}")


def log_detection(percent, image_path):
    if percent is None:
        percent = 0.0
    with sqlite3.connect(config.DB_PATH) as conn:
        conn.execute("INSERT INTO detections (percent, image_path) VALUES (?, ?)", (percent, image_path))
        conn.commit()



def fetch_detections(limit=10):
    """Fetch the most recent detections."""
    with sqlite3.connect(config.DB_PATH) as conn:
        cursor = conn.execute(
            "SELECT timestamp, percent, image_path FROM detections ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        )
        data = cursor.fetchall()
    return data
