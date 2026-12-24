
import sqlite3

def create_database():

    # Connect to SQLite database
    connection = sqlite3.connect("job_detection.db")

    cursor = connection.cursor()

    # Create prediction history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_text TEXT NOT NULL,
            result TEXT NOT NULL,
            score REAL NOT NULL,
            prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()

    print("Database created successfully!")


if __name__ == "__main__":
    create_database()
