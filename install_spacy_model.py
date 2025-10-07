import subprocess
import sys
import os

def install_spacy_model():
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "spacy==3.7.5"])
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        with open("spacy_install_success.txt", "w") as f:
            f.write("Spacy model installed successfully")
        print("Spacy model installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"Failed to install spacy model: {e}")
        sys.exit(1)

if __name__ == "__main__":
    install_spacy_model()