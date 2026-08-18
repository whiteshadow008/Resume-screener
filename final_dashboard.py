
import sqlite3

def final_dashboard():
    conn = sqlite3.connect('talent_intelligence.db')
    cur = conn.cursor()
    
    # Simple direct counts
    cur.execute("SELECT COUNT(*) FROM raw_resumes")
    total = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM raw_resumes WHERE status='ingested'")
    ingested = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM raw_resumes WHERE status='completed'")
    completed = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM students")
    students = cur.fetchone()[0]
    
    # Active parsing (started but not finished)
    cur.execute("SELECT COUNT(DISTINCT student_id) FROM pipeline_logs WHERE phase='parsing' AND status='success'")
    parsing_success = cur.fetchone()[0]
    
    print("\n🚀 RESUME SCRRENER - LIVE STATS")
    print("--------------------------------")
    print(f"📥 Total Uploaded:   {total}")
    print(f"⏳ Pending Queue:   {ingested}")
    print(f"🧠 Parsing Success: {parsing_success}")
    print(f"✅ Fully Completed: {completed}")
    print(f"👤 Profiles Created: {students}")
    
    print("\n🏁 PER-PHASE BREAKDOWN")
    cur.execute("SELECT phase, COUNT(*) FROM pipeline_logs WHERE status='success' GROUP BY phase")
    for phase, count in cur.fetchall():
        print(f"   {phase:<15}: {count} records")

    print("\n🚨 FAILURES")
    cur.execute("SELECT phase, COUNT(*) FROM pipeline_logs WHERE status='failed' GROUP BY phase")
    for phase, count in cur.fetchall():
        print(f"   {phase:<15}: {count} failures")
    
    conn.close()

if __name__ == "__main__":
    final_dashboard()
