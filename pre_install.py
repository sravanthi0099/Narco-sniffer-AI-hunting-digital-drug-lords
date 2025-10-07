import subprocess
import sys

def install_package(package):
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    except subprocess.CalledProcessError as e:
        print(f"Failed to install {package}: {e}")
        sys.exit(1)

packages = [
    "ultralytics==8.2.90",
    "easyocr==1.7.2"
]

for package in packages:
    install_package(package)