import sqlite3

DB_PATH = "database.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # ---------------- USERS TABLE ----------------
    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT,
        security_question TEXT,
        security_answer TEXT,
        last_login TEXT
    )
    """)

    # ---------------- ACTIVITY TABLE ----------------
    c.execute("""
    CREATE TABLE IF NOT EXISTS activity (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        filename TEXT,
        file_type TEXT,
        model TEXT,
        date TEXT
    )
    """)

    conn.commit()
    conn.close()
    print("✔ Database and tables created successfully.")

if __name__ == "__main__":
    init_db()
