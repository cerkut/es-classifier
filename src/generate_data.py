"""
Generate synthetic audio data for ES-Classifier training.
Creates audio samples that need de-essing (sibilant) and those that don't.
"""

import numpy as np
import os
from utils import save_audio, normalize_audio


def generate_sibilant_audio(duration: float = 2.0, sr: int = 16000) -> np.ndarray:
    """
    Generate synthetic audio with sibilance (high-frequency content).
    Simulates vocals with strong 's' sounds.
    
    Args:
        duration: Duration in seconds
        sr: Sample rate
    
    Returns:
        Audio signal with sibilance
    """
    t = np.linspace(0, duration, int(sr * duration))
    
    # Base vocal-like tone (fundamental + harmonics)
    fundamental = 200  # Hz
    audio = 0.3 * np.sin(2 * np.pi * fundamental * t)
    audio += 0.2 * np.sin(2 * np.pi * fundamental * 2 * t)
    audio += 0.1 * np.sin(2 * np.pi * fundamental * 3 * t)
    
    # Add strong sibilance (4k-10kHz range)
    # This simulates 's', 'sh', 'ch' sounds
    sibilance_freqs = [5000, 6500, 8000, 9500]
    for freq in sibilance_freqs:
        # Create bursts of sibilance
        envelope = np.abs(np.sin(2 * np.pi * 2 * t))  # Modulation
        audio += 0.4 * envelope * np.sin(2 * np.pi * freq * t)
    
    # Add high-frequency noise (characteristic of sibilance)
    high_freq_noise = np.random.randn(len(t))
    # High-pass filter the noise
    from scipy import signal
    sos = signal.butter(4, 4000 / (sr / 2), btype='high', output='sos')
    high_freq_noise = signal.sosfilt(sos, high_freq_noise)
    audio += 0.2 * high_freq_noise
    
    return normalize_audio(audio)


def generate_non_sibilant_audio(duration: float = 2.0, sr: int = 16000) -> np.ndarray:
    """
    Generate synthetic audio without sibilance (low-frequency content).
    Simulates bass, pads, or vocals without 's' sounds.
    
    Args:
        duration: Duration in seconds
        sr: Sample rate
    
    Returns:
        Audio signal without sibilance
    """
    t = np.linspace(0, duration, int(sr * duration))
    
    # Option 1: Bass-like sound
    if np.random.rand() > 0.5:
        fundamental = np.random.randint(80, 200)  # Hz
        audio = 0.5 * np.sin(2 * np.pi * fundamental * t)
        audio += 0.3 * np.sin(2 * np.pi * fundamental * 2 * t)
        audio += 0.2 * np.sin(2 * np.pi * fundamental * 3 * t)
        
        # Add some low-frequency modulation
        lfo = 0.2 * np.sin(2 * np.pi * 3 * t)
        audio = audio * (1 + lfo)
    
    # Option 2: Pad-like sound (mid-range, smooth)
    else:
        freqs = [300, 400, 500, 600]
        audio = np.zeros(len(t))
        for freq in freqs:
            audio += 0.25 * np.sin(2 * np.pi * freq * t)
        
        # Add smooth envelope
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)
        audio = audio * envelope
    
    # Add minimal high-frequency content (but not in sibilance range)
    audio += 0.05 * np.sin(2 * np.pi * 2000 * t)
    
    # Add low-frequency noise
    low_freq_noise = np.random.randn(len(t))
    from scipy import signal
    sos = signal.butter(4, 2000 / (sr / 2), btype='low', output='sos')
    low_freq_noise = signal.sosfilt(sos, low_freq_noise)
    audio += 0.05 * low_freq_noise
    
    return normalize_audio(audio)


def generate_dataset(output_dir: str, n_samples_per_class: int = 5, 
                     duration: float = 2.0, sr: int = 16000):
    """
    Generate synthetic dataset for training.
    
    Args:
        output_dir: Output directory for audio files
        n_samples_per_class: Number of samples to generate per class
        duration: Duration of each sample in seconds
        sr: Sample rate
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Generating {n_samples_per_class} samples per class...")
    
    # Generate sibilant samples (needs de-esser)
    sibilant_dir = os.path.join(output_dir, 'needs_deesser')
    os.makedirs(sibilant_dir, exist_ok=True)
    
    for i in range(n_samples_per_class):
        audio = generate_sibilant_audio(duration=duration, sr=sr)
        filename = f"sibilant_{i+1:03d}.wav"
        filepath = os.path.join(sibilant_dir, filename)
        save_audio(audio, filepath, sr=sr)
        print(f"  Created: {filename}")
    
    # Generate non-sibilant samples (no de-esser needed)
    non_sibilant_dir = os.path.join(output_dir, 'no_deesser')
    os.makedirs(non_sibilant_dir, exist_ok=True)
    
    for i in range(n_samples_per_class):
        audio = generate_non_sibilant_audio(duration=duration, sr=sr)
        filename = f"non_sibilant_{i+1:03d}.wav"
        filepath = os.path.join(non_sibilant_dir, filename)
        save_audio(audio, filepath, sr=sr)
        print(f"  Created: {filename}")
    
    print(f"\nDataset generation complete!")
    print(f"Total samples: {n_samples_per_class * 2}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    # Generate dataset
    output_dir = "../data/raw"
    generate_dataset(output_dir, n_samples_per_class=5, duration=2.0, sr=16000)
