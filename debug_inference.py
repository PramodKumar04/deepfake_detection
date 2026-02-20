import sys
import os
import cv2
import numpy as np
import torch
import traceback

# Add backend to sys.path
sys.path.append(os.path.join(os.getcwd(), 'backend'))

try:
    from backend.model_loader import load_model
    from backend.inference import predict_video
except ImportError:
    # Try adding just the current directory if running from backend
    sys.path.append(os.getcwd())
    from model_loader import load_model
    from inference import predict_video

def create_dummy_video(filename="dummy.mp4"):
    height, width = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, 30.0, (width, height))
    
    # Create black frames
    for _ in range(30):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Add a white rectangle to simulate a "face" so face detection doesn't fail immediately
        cv2.rectangle(frame, (200, 150), (440, 390), (255, 255, 255), -1)
        out.write(frame)
    
    out.release()
    print(f"Created {filename}")

def test_inference():
    video_path = "dummy.mp4"
    create_dummy_video(video_path)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = os.path.join(os.getcwd(), "backend", "spatial.pth")
    
    print(f"Loading model from {model_path} on {device}...")
    try:
        model = load_model(model_path, device)
        print("Model loaded.")
        
        print(f"Running inference on {video_path}...")
        result = predict_video(video_path, model, device)
        print("Inference Result:", result)
        
    except Exception as e:
        print("ERROR OCCURRED:")
        traceback.print_exc()
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)

if __name__ == "__main__":
    test_inference()
