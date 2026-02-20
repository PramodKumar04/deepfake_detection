import sys
import os

# Add the current directory to sys.path so we can import backend modules
sys.path.append(os.path.join(os.getcwd(), 'backend'))

import torch
import numpy as np
from unittest.mock import MagicMock, patch

# Mock modules that might rely on heavy dependencies or GPUs if not available
# We just want to test the logic flow of predict_video, not the model accuracy itself
# However, to test predict_video we need the actual function.

from backend.inference import predict_video

def test_inference_logic():
    print("Testing inference logic...")
    
    # Mock model
    mock_model = MagicMock()
    # Mock return value of model(input) -> sigmoid -> scalar
    # Let's simulate a 'FAKE' video (high scores)
    def mock_forward(x):
        # Return a tensor that sigmoid will map to ~0.8
        return torch.tensor([[1.386]]) # sigmoid(1.386) ~= 0.8
    
    mock_model.side_effect = mock_forward
    
    # Mock extract_frames to return dummy list of frames
    # We need to mock utils.frame_extractor.extract_frames
    # and utils.face_detector.detect_faces
    
    with patch('backend.inference.extract_frames') as mock_extract, \
         patch('backend.inference.detect_faces') as mock_detect:
         
        # Setup mocks
        mock_extract.return_value = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(5)]
        
        # Detect one face per frame
        # Returns list of (x, y, w, h)
        mock_detect.return_value = [(10, 10, 100, 100)]
        
        device = 'cpu'
        video_path = "dummy.mp4"
        
        # Test FAKE case
        print("\n--- Test Case: FAKE ---")
        mock_model.side_effect = lambda x: torch.tensor([[2.0]]) # sigmoid(2.0) ~= 0.88
        result = predict_video(video_path, mock_model, device)
        print("Result:", result)
        assert result['prediction'] == 'FAKE'
        assert result['fake_percentage'] > 60
        assert 'frame_predictions' in result
        
        # Test MODERATE case
        print("\n--- Test Case: MODERATE ---")
        mock_model.side_effect = lambda x: torch.tensor([[0.2]]) # sigmoid(0.2) ~= 0.55
        result = predict_video(video_path, mock_model, device)
        print("Result:", result)
        assert result['prediction'] == 'MODERATE'
        assert 50 < result['fake_percentage'] <= 60
        
        # Test REAL case
        print("\n--- Test Case: REAL ---")
        mock_model.side_effect = lambda x: torch.tensor([[-2.0]]) # sigmoid(-2.0) ~= 0.12
        result = predict_video(video_path, mock_model, device)
        print("Result:", result)
        assert result['prediction'] == 'REAL'
        assert result['fake_percentage'] <= 50

if __name__ == "__main__":
    try:
        test_inference_logic()
        print("\nScan complete. Logic verified.")
    except Exception as e:
        print(f"\nTest Failed: {e}")
        import traceback
        traceback.print_exc()
