"""
Inference script for ES-Classifier.
Test the trained model on audio files.
"""

import numpy as np
import os
import glob
import tensorflow as tf
import pickle
import json
from typing import Dict, List

from feature_extraction import AudioFeatureExtractor
from utils import load_audio


class ESClassifierInference:
    """Inference engine for ES-Classifier."""
    
    def __init__(self, model_path: str, scaler_path: str):
        """
        Initialize inference engine.
        
        Args:
            model_path: Path to TFLite model
            scaler_path: Path to saved scaler
        """
        # Load TFLite model
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        # Get input and output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Load scaler
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        # Initialize feature extractor
        self.feature_extractor = AudioFeatureExtractor()
        
        print(f"Model loaded: {model_path}")
        print(f"Input shape: {self.input_details[0]['shape']}")
        print(f"Output shape: {self.output_details[0]['shape']}")
    
    def predict(self, audio: np.ndarray) -> Dict:
        """
        Predict whether audio needs de-essing.
        
        Args:
            audio: Audio signal
        
        Returns:
            Dictionary with prediction results
        """
        # Extract features
        features = self.feature_extractor.extract_all_features(audio)
        
        # Normalize
        features_normalized = self.scaler.transform(features.reshape(1, -1))
        
        # Convert to float32
        features_normalized = features_normalized.astype(np.float32)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], features_normalized)
        self.interpreter.invoke()
        
        # Get output
        output = self.interpreter.get_tensor(self.output_details[0]['index'])
        confidence = float(output[0][0])
        
        # Determine prediction
        needs_deesser = confidence > 0.5
        
        return {
            'needs_deesser': needs_deesser,
            'confidence': confidence,
            'label': 'Needs De-esser' if needs_deesser else 'No De-esser',
            'features': features
        }
    
    def predict_file(self, audio_path: str) -> Dict:
        """
        Predict from audio file.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dictionary with prediction results
        """
        # Load audio
        audio, sr = load_audio(audio_path, sr=16000)
        
        # Predict
        result = self.predict(audio)
        result['file'] = audio_path
        
        return result
    
    def predict_batch(self, audio_paths: List[str]) -> List[Dict]:
        """
        Predict for multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
        
        Returns:
            List of prediction results
        """
        results = []
        for audio_path in audio_paths:
            result = self.predict_file(audio_path)
            results.append(result)
        return results


def main():
    """Main inference function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='ES-Classifier Inference')
    parser.add_argument('--model', type=str, default='../models/model.tflite',
                       help='Path to TFLite model')
    parser.add_argument('--scaler', type=str, default='../models/scaler.pkl',
                       help='Path to scaler')
    parser.add_argument('--audio', type=str, required=True,
                       help='Path to audio file or directory')
    parser.add_argument('--show-features', action='store_true',
                       help='Show feature values')
    
    args = parser.parse_args()
    
    # Initialize inference engine
    inference = ESClassifierInference(args.model, args.scaler)
    
    # Get audio files
    if os.path.isfile(args.audio):
        audio_files = [args.audio]
    elif os.path.isdir(args.audio):
        audio_files = glob.glob(os.path.join(args.audio, '*.wav'))
    else:
        print(f"Error: {args.audio} not found")
        return
    
    print(f"\nProcessing {len(audio_files)} audio file(s)...\n")
    
    # Run inference
    results = inference.predict_batch(audio_files)
    
    # Display results
    for result in results:
        filename = os.path.basename(result['file'])
        label = result['label']
        confidence = result['confidence']
        
        print(f"File: {filename}")
        print(f"  Prediction: {label}")
        print(f"  Confidence: {confidence:.4f}")
        
        if args.show_features:
            feature_names = inference.feature_extractor.get_feature_names()
            print(f"  Features:")
            for name, value in zip(feature_names[:5], result['features'][:5]):
                print(f"    {name}: {value:.4f}")
        
        print()


if __name__ == "__main__":
    main()
