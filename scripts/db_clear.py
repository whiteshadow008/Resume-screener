import os
import sys
from sqlalchemy import text
from core.database import SessionLocal, Base, engine

def clear_database():
    print("⚠️  Preparing to clear ALL records from the database...")
    db = SessionLocal()
    
    try:
        # Get all table names from Base metadata
        # We need to drop/delete in order or just use TRUNCATE with CASCADE (Postgres)
        # For SQLite, we can just delete from all tables.
        
        # Disable foreign key checks for SQLite to make it easier
        if engine.name == 'sqlite':
            db.execute(text("PRAGMA foreign_keys = OFF;"))
        
        # We iterate in reverse order of creation to respect some dependencies, 
        # but PRAGMA foreign_keys = OFF helps a lot for SQLite.
        tables = reversed(Base.metadata.sorted_tables)
        
        for table in tables:
            print(f"🗑️  Clearing table: {table.name}")
            db.execute(table.delete())
        
        if engine.name == 'sqlite':
            db.execute(text("PRAGMA foreign_keys = ON;"))
            
        db.commit()
        print("✅ All record entries deleted successfully.")

        # Clear physical uploads
        upload_dir = "./uploads"
        if os.path.exists(upload_dir):
            print(f"📂 Clearing physical uploads in {upload_dir}...")
            # We keep the directory but delete contents
            for filename in os.listdir(upload_dir):
                file_path = os.path.join(upload_dir, filename)
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        import shutil
                        shutil.rmtree(file_path)
                except Exception as e:
                    print(f'Failed to delete {file_path}. Reason: {e}')
            print("✅ Uploads directory cleared.")
        
    except Exception as e:
        db.rollback()
        print(f"❌ Failed to clear database: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()

if __name__ == "__main__":
    force = "--force" in sys.argv
    if force:
        clear_database()
    else:
        confirm = input("Are you sure you want to delete ALL records? This cannot be undone! (y/n): ")
        if confirm.lower() == 'y':
            clear_database()
        else:
            print("Operation cancelled.")
