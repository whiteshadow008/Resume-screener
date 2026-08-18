
import sqlite3
import os

db_path = "talent_intelligence.db"
if not os.path.exists(db_path):
    print(f"Database not found at {db_path}")
    exit(1)

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

try:
    cursor.execute("PRAGMA table_info(raw_resumes)")
    columns = [row[1] for row in cursor.fetchall()]
    print(f"Columns in 'raw_resumes' table: {columns}")
    
    if "storage_path" not in columns:
        print("Adding 'storage_path' column...")
        cursor.execute("ALTER TABLE raw_resumes ADD COLUMN storage_path VARCHAR(500)")
        conn.commit()
    
    if "error_message" not in columns:
        print("Adding 'error_message' column...")
        cursor.execute("ALTER TABLE raw_resumes ADD COLUMN error_message TEXT")
        conn.commit()
    
    if "upload_timestamp" not in columns:
        print("Adding 'upload_timestamp' column...")
        cursor.execute("ALTER TABLE raw_resumes ADD COLUMN upload_timestamp DATETIME")
        conn.commit()

    if "task_id" not in columns:
        print("Adding 'task_id' column...")
        cursor.execute("ALTER TABLE raw_resumes ADD COLUMN task_id VARCHAR(255)")
        conn.commit()
        
    print("Database migration for 'raw_resumes' successful.")
        
except Exception as e:
    print(f"Error: {e}")
finally:
    conn.close()
