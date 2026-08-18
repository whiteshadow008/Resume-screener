import sqlite3

def migrate():
    conn = sqlite3.connect('talent_intelligence.db')
    cursor = conn.cursor()
    
    # 1. Add missing columns to students table
    columns_to_add = [
        ('github_link', 'TEXT'),
        ('linkedin_link', 'TEXT'),
        ('github_data', 'JSON'),
        ('linkedin_data', 'JSON'),
        ('skill_evidence', 'JSON'),
        ('ats_score', 'FLOAT'),
        ('git_score', 'FLOAT'),
        ('linkedin_score', 'FLOAT'),
        ('total_score', 'FLOAT'),
        ('scores_breakdown', 'JSON')
    ]
    
    for col, type in columns_to_add:
        try:
            cursor.execute(f"ALTER TABLE students ADD COLUMN {col} {type}")
            print(f"Added column {col} to students")
        except sqlite3.OperationalError:
            print(f"Column {col} already exists in students")
            
    # 2. Add missing tables if not exist (via init_db logic usually, but let's be safe)
    try:
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS job_descriptions (
                id INTEGER PRIMARY KEY,
                title VARCHAR(255),
                company VARCHAR(255),
                description TEXT,
                required_skills JSON,
                created_at DATETIME
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS shortlists (
                id INTEGER PRIMARY KEY,
                recruiter_id VARCHAR(100),
                job_title VARCHAR(255),
                student_id INTEGER REFERENCES students(id),
                created_at DATETIME
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pipeline_metrics (
                id INTEGER PRIMARY KEY,
                phase VARCHAR(100),
                processed_records INTEGER,
                average_time_ms FLOAT,
                failure_count INTEGER DEFAULT 0,
                timestamp DATETIME
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pipeline_logs (
                id INTEGER PRIMARY KEY,
                student_id VARCHAR(100),
                phase VARCHAR(100),
                status VARCHAR(50),
                error_message TEXT,
                retry_count INTEGER DEFAULT 0,
                timestamp DATETIME
            )
        """)
        print("Ensured all Phase 9 tables exist")
    except Exception as e:
        print(f"Error creating tables: {e}")
        
    conn.commit()
    conn.close()
    print("Migration successful")

if __name__ == "__main__":
    migrate()
