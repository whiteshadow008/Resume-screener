
import sqlite3
import datetime

def show_dashboard():
    db_path = "talent_intelligence.db"
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    
    print("\n" + "="*50)
    print("       RESUME SCREENER: OPERATIONAL DASHBOARD")
    print("="*50)
    
    # 1. High-level counts
    cur.execute("SELECT status, COUNT(*) FROM raw_resumes GROUP BY status")
    statuses = dict(cur.fetchall())
    total_raw = sum(statuses.values())
    
    cur.execute("SELECT COUNT(*) FROM students")
    total_students = cur.fetchone()[0]
    
    print(f"\n📊 SUMMARY STATS")
    print(f"   Total Raw Resumes:   {total_raw}")
    print(f"   Ingested (Queue):    {statuses.get('ingested', 0)}")
    print(f"   Processing (Active): {statuses.get('processing', 0)}")
    print(f"   Completed:           {statuses.get('completed', 0)}")
    print(f"   Failed (Critical):   {statuses.get('failed', 0)}")
    print(f"   Verified Students:   {total_students}")
    
    # 2. Detailed Phase Stats (from logs)
    print(f"\n⚡ PIPELINE PHASE ACTIVITY")
    cur.execute("SELECT phase, status, COUNT(*) FROM pipeline_logs GROUP BY phase, status")
    phase_stats = cur.fetchall()
    if not phase_stats:
        print("   No phase activity recorded yet.")
    else:
        print(f"   {'PHASE':<20} | {'STATUS':<10} | {'COUNT':<5}")
        print(f"   {'-'*40}")
        for phase, status, count in phase_stats:
            print(f"   {phase:<20} | {status:<10} | {count:<5}")
            
    # 3. Efficiency / Speed
    print(f"\n⏱️  PERFORMANCE (Avg Success Time)")
    cur.execute("SELECT phase, AVG(duration_ms) FROM pipeline_logs WHERE status='success' GROUP BY phase")
    latencies = cur.fetchall()
    if not latencies:
        print("   No success data yet.")
    else:
        for phase, avg_time in latencies:
            print(f"   {phase:<20}: {avg_time:.2f} ms")
            
    # 4. Critical Failures
    cur.execute("SELECT student_id, phase, error_message FROM pipeline_logs WHERE status='failed' ORDER BY timestamp DESC LIMIT 3")
    errors = cur.fetchall()
    if errors:
        print(f"\n🚨 RECENT ERROR LOGS")
        for sid, phase, msg in errors:
            print(f"   Student ID: {sid[:8]}... | Phase: {phase}")
            print(f"   Error: {msg[:100]}...")
            
    # 5. Last Active Activity
    cur.execute("SELECT student_id, phase, timestamp FROM pipeline_logs ORDER BY timestamp DESC LIMIT 1")
    last = cur.fetchone()
    if last:
        print(f"\n🕒 LAST SYSTEM ACTIVITY: {last[2]} (Phase: {last[1]})")
        
    print("\n" + "="*50 + "\n")
    conn.close()

if __name__ == "__main__":
    show_dashboard()
