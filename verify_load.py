import torch
import sys
import os

LOG_FILE = "verify_log.txt"

def log(msg):
    with open(LOG_FILE, "a") as f:
        f.write(msg + "\n")
    print(msg)

log("Starting verification script...")

# Add backend to path
sys.path.append(os.path.join(os.getcwd(), 'backend'))

try:
    from model_loader import load_model
    log("Imported load_model successfully.")
except Exception as e:
    log(f"Failed to import load_model: {e}")
    sys.exit(1)

MODEL_PATH = "backend/best_ffpp_model.pth"
DEVICE = "cpu"

try:
    if not os.path.exists(MODEL_PATH):
        log(f"Model file not found at {MODEL_PATH}")
        sys.exit(1)
        
    log(f"Loading model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH, DEVICE)
    log("Model loaded successfully!")
except Exception as e:
    log(f"Failed to load model: {e}")
    # Print full traceback to log
    import traceback
    log(traceback.format_exc())
    sys.exit(1)
