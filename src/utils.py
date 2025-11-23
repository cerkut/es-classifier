"""
Utility functions for ES-Classifier project.
Includes audio loading, preprocessing, and data augmentation.
"""

import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, Optional
import os


def load_audio(file_path: str, sr: int = 16000, duration: Optional[float] = None) -> Tuple[np.ndarray, int]:
    """
    Load audio file and resample to target sample rate.
    
    Args:
        file_path: Path to audio file
        sr: Target sample rate (default: 16000 Hz for Edge Impulse)
        duration: Optional duration to load (in seconds)
    
    Returns:
        Tuple of (audio_data, sample_rate)
    """
    audio, sample_rate = librosa.load(file_path, sr=sr, duration=duration)
    return audio, sample_rate


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    Normalize audio to [-1, 1] range.
    
    Args:
        audio: Audio signal
    
    Returns:
        Normalized audio signal
    """
    max_val = np.abs(audio).max()
    if max_val > 0:
        return audio / max_val
    return audio


def add_noise(audio: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
    """
    Add random noise to audio signal.
    
    Args:
        audio: Audio signal
        noise_factor: Amount of noise to add
    
    Returns:
        Audio with added noise
    """
    noise = np.random.randn(len(audio))
    augmented = audio + noise_factor * noise
    return normalize_audio(augmented)


def pitch_shift(audio: np.ndarray, sr: int, n_steps: float = 2.0) -> np.ndarray:
    """
    Shift pitch of audio signal.
    
    Args:
        audio: Audio signal
        sr: Sample rate
        n_steps: Number of semitones to shift
    
    Returns:
        Pitch-shifted audio
    """
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)


def time_stretch(audio: np.ndarray, rate: float = 1.1) -> np.ndarray:
    """
    Time-stretch audio signal.
    
    Args:
        audio: Audio signal
        rate: Stretch factor (>1 = faster, <1 = slower)
    
    Returns:
        Time-stretched audio
    """
    return librosa.effects.time_stretch(audio, rate=rate)


def save_audio(audio: np.ndarray, file_path: str, sr: int = 16000):
    """
    Save audio to file.
    
    Args:
        audio: Audio signal
        file_path: Output file path
        sr: Sample rate
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    sf.write(file_path, audio, sr)


def split_dataset(data: np.ndarray, labels: np.ndarray, 
                  train_ratio: float = 0.7, val_ratio: float = 0.15, 
                  random_state: int = 42) -> Tuple:
    """
    Split dataset into train, validation, and test sets.
    
    Args:
        data: Feature data
        labels: Labels
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        random_state: Random seed
    
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    from sklearn.model_selection import train_test_split
    
    # First split: train and temp (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        data, labels, train_size=train_ratio, random_state=random_state, stratify=labels
    )
    
    # Second split: val and test
    val_ratio_adjusted = val_ratio / (1 - train_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, train_size=val_ratio_adjusted, random_state=random_state, stratify=y_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test
