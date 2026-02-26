import sys
import os

print(f"Python Version: {sys.version}")
print(f"Executable: {sys.executable}")
print("-" * 20)

try:
    import cv2
    print(f"OpenCV Version: {cv2.__version__}")
    print("SUCCESS: OpenCV is correctly installed and imported.")
except ImportError as e:
    print(f"ERROR: Could not import cv2. {e}")
except Exception as e:
    print(f"AN UNEXPECTED ERROR OCCURRED: {e}")

print("-" * 20)
print("Search Paths (sys.path):")
for path in sys.path:
    print(f" - {path}")
