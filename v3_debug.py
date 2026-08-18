import uvicorn
import os
import sys

# Set PYTHONPATH
sys.path.append(os.getcwd())

if __name__ == "__main__":
    print("🚀 Starting Server in DEBUG mode...")
    try:
        uvicorn.run(
            "main:app",
            host="127.0.0.1",
            port=8000,
            log_level="info",
            workers=1
        )
    except Exception as e:
        print(f"🔥 SERVER CRASHED: {e}")
        import traceback
        traceback.print_exc()
