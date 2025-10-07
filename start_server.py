import os
import subprocess
import webbrowser
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def start_server():
    try:
        logger.info("Starting Uvicorn server...")
        process = subprocess.Popen(["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"], shell=True)
        time.sleep(2)  # Wait for server to start
        logger.info("Opening browser at http://localhost:8000")
        webbrowser.open("http://localhost:8000")
        process.wait()  # Keep process running
    except Exception as e:
        logger.error(f"Failed to start server: {e}")

if __name__ == "__main__":
    start_server()