"""
Training script for ES-Classifier.
Trains a binary classifier to detect whether audio needs de-essing.
"""

import numpy as np
import pandas as pd
import os
import glob
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import json

from feature_extraction import AudioFeatureExtractor
from utils import load_audio, split_dataset


class ESClassifier:
    """ES-Classifier model for detecting sibilance."""
    
    def __init__(self, input_dim: int = 18):
        """
        Initialize classifier.
        
        Args:
            input_dim: Input feature dimension
        """
        self.input_dim = input_dim
        self.model = None
        self.scaler = StandardScaler()
        self.feature_extractor = AudioFeatureExtractor()
        
    def build_model(self):
        """Build the neural network model."""
        model = keras.Sequential([
            keras.layers.Input(shape=(self.input_dim,)),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(16, activation='relu'),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        self.model = model
        return model
    
    def prepare_dataset(self, data_dir: str) -> tuple:
        """
        Prepare dataset from audio files.
        
        Args:
            data_dir: Directory containing audio files
        
        Returns:
            Tuple of (features, labels)
        """
        features_list = []
        labels_list = []
        
        # Load sibilant samples (needs de-esser = 1)
        sibilant_dir = os.path.join(data_dir, 'needs_deesser')
        if os.path.exists(sibilant_dir):
            sibilant_files = glob.glob(os.path.join(sibilant_dir, '*.wav'))
            print(f"Loading {len(sibilant_files)} sibilant samples...")
            
            for file_path in sibilant_files:
                audio, sr = load_audio(file_path, sr=16000)
                features = self.feature_extractor.extract_all_features(audio)
                features_list.append(features)
                labels_list.append(1)  # Needs de-esser
        
        # Load non-sibilant samples (no de-esser = 0)
        non_sibilant_dir = os.path.join(data_dir, 'no_deesser')
        if os.path.exists(non_sibilant_dir):
            non_sibilant_files = glob.glob(os.path.join(non_sibilant_dir, '*.wav'))
            print(f"Loading {len(non_sibilant_files)} non-sibilant samples...")
            
            for file_path in non_sibilant_files:
                audio, sr = load_audio(file_path, sr=16000)
                features = self.feature_extractor.extract_all_features(audio)
                features_list.append(features)
                labels_list.append(0)  # No de-esser needed
        
        features = np.array(features_list)
        labels = np.array(labels_list)
        
        print(f"Dataset prepared: {len(features)} samples, {features.shape[1]} features")
        return features, labels
    
    def train(self, data_dir: str, epochs: int = 100, batch_size: int = 8, 
              validation_split: float = 0.2):
        """
        Train the classifier.
        
        Args:
            data_dir: Directory containing training data
            epochs: Number of training epochs
            batch_size: Batch size
            validation_split: Validation split ratio
        """
        # Prepare dataset
        features, labels = self.prepare_dataset(data_dir)
        
        # Split dataset
        X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
            features, labels, train_ratio=0.6, val_ratio=0.2
        )
        
        print(f"\nDataset split:")
        print(f"  Train: {len(X_train)} samples")
        print(f"  Val: {len(X_val)} samples")
        print(f"  Test: {len(X_test)} samples")
        
        # Normalize features
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)
        
        # Build model
        self.build_model()
        print("\nModel architecture:")
        self.model.summary()
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=15, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
            )
        ]
        
        # Train
        print("\nTraining model...")
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate on test set
        print("\nEvaluating on test set...")
        test_loss, test_acc, test_precision, test_recall = self.model.evaluate(X_test, y_test)
        print(f"Test accuracy: {test_acc:.4f}")
        print(f"Test precision: {test_precision:.4f}")
        print(f"Test recall: {test_recall:.4f}")
        
        # Predictions
        y_pred = (self.model.predict(X_test) > 0.5).astype(int).flatten()
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['No De-esser', 'Needs De-esser']))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return history
    
    def save_model(self, model_dir: str):
        """
        Save model and scaler.
        
        Args:
            model_dir: Directory to save model
        """
        os.makedirs(model_dir, exist_ok=True)
        
        # Save Keras model using export for TFLite compatibility
        keras_path = os.path.join(model_dir, 'saved_model')
        self.model.export(keras_path)
        print(f"Saved Keras model to {keras_path}")
        
        # Save scaler
        scaler_path = os.path.join(model_dir, 'scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"Saved scaler to {scaler_path}")
        
        # Save feature names
        feature_names = self.feature_extractor.get_feature_names()
        feature_names_path = os.path.join(model_dir, 'feature_names.json')
        with open(feature_names_path, 'w') as f:
            json.dump(feature_names, f, indent=2)
        print(f"Saved feature names to {feature_names_path}")
    
    def convert_to_tflite(self, model_dir: str, quantize: bool = False):
        """
        Convert model to TensorFlow Lite format for Edge Impulse.
        
        Args:
            model_dir: Directory containing saved model
            quantize: Whether to apply quantization
        """
        keras_path = os.path.join(model_dir, 'saved_model')
        tflite_path = os.path.join(model_dir, 'model.tflite')
        
        # Convert to TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model(keras_path)
        
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            print("Applying quantization...")
        
        tflite_model = converter.convert()
        
        # Save TFLite model
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        model_size = os.path.getsize(tflite_path) / 1024  # KB
        print(f"Saved TFLite model to {tflite_path}")
        print(f"Model size: {model_size:.2f} KB")
        
        return tflite_path


def main():
    """Main training function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ES-Classifier')
    parser.add_argument('--data-dir', type=str, default='../data/raw',
                       help='Directory containing training data')
    parser.add_argument('--model-dir', type=str, default='../models',
                       help='Directory to save model')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--quantize', action='store_true',
                       help='Apply quantization to TFLite model')
    
    args = parser.parse_args()
    
    # Create classifier
    classifier = ESClassifier()
    
    # Train
    history = classifier.train(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    # Save model
    classifier.save_model(args.model_dir)
    
    # Convert to TFLite
    classifier.convert_to_tflite(args.model_dir, quantize=args.quantize)
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
