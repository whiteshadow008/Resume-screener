import shutil
import os
import datetime
import sqlite3

def backup_system():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = f"./backups/{timestamp}"
    os.makedirs(backup_dir, exist_ok=True)
    
    # 1. Backup Structured Database
    db_file = "talent_intelligence.db"
    if os.path.exists(db_file):
        shutil.copy2(db_file, f"{backup_dir}/{db_file}")
        print(f"Structured DB backed up to {backup_dir}")
    
    # 2. Backup Vector Database
    chroma_dir = "./chroma_db"
    if os.path.exists(chroma_dir):
        shutil.copytree(chroma_dir, f"{backup_dir}/chroma_db")
        print(f"Vector DB (Chroma) backed up to {backup_dir}")
        
    # 3. Cleanup old backups (Keep last 7 days)
    # Logic implementation here...
    
if __name__ == "__main__":
    backup_system()
