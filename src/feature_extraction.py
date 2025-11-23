"""
Feature extraction for ES-Classifier.
Implements spectral-ratio detection and additional audio features for sibilance detection.
"""

import numpy as np
import librosa
from typing import Dict, Tuple
from scipy import signal


class AudioFeatureExtractor:
    """Extract audio features for de-esser classification."""
    
    def __init__(self, sr: int = 16000, n_fft: int = 2048, hop_length: int = 512):
        """
        Initialize feature extractor.
        
        Args:
            sr: Sample rate (default: 16000 Hz)
            n_fft: FFT window size
            hop_length: Hop length for STFT
        """
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        
    def compute_spectral_ratio(self, audio: np.ndarray) -> float:
        """
        Compute spectral ratio: band-pass filtered energy (4k-10kHz) / broadband energy.
        This is the primary feature for sibilance detection.
        
        Args:
            audio: Audio signal
        
        Returns:
            Spectral ratio value
        """
        # Design band-pass filter for 4k-10kHz
        nyquist = self.sr / 2
        low_freq = 4000 / nyquist
        high_freq = min(10000, nyquist - 100) / nyquist  # Ensure below Nyquist
        
        # Create band-pass filter
        sos_bandpass = signal.butter(4, [low_freq, high_freq], btype='band', output='sos')
        filtered_audio = signal.sosfilt(sos_bandpass, audio)
        
        # Compute energies
        bandpass_energy = np.sum(filtered_audio ** 2)
        broadband_energy = np.sum(audio ** 2)
        
        # Compute ratio (avoid division by zero)
        if broadband_energy > 0:
            ratio = bandpass_energy / broadband_energy
        else:
            ratio = 0.0
            
        return ratio
    
    def compute_spectral_centroid(self, audio: np.ndarray) -> float:
        """
        Compute spectral centroid (center of mass of spectrum).
        Higher values indicate brighter/more sibilant sounds.
        
        Args:
            audio: Audio signal
        
        Returns:
            Mean spectral centroid
        """
        centroid = librosa.feature.spectral_centroid(
            y=audio, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length
        )
        return np.mean(centroid)
    
    def compute_spectral_rolloff(self, audio: np.ndarray, roll_percent: float = 0.85) -> float:
        """
        Compute spectral rolloff (frequency below which X% of energy is contained).
        
        Args:
            audio: Audio signal
            roll_percent: Percentage of energy (default: 0.85)
        
        Returns:
            Mean spectral rolloff
        """
        rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sr, n_fft=self.n_fft, 
            hop_length=self.hop_length, roll_percent=roll_percent
        )
        return np.mean(rolloff)
    
    def compute_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """
        Compute Mel-Frequency Cepstral Coefficients.
        
        Args:
            audio: Audio signal
            n_mfcc: Number of MFCCs to compute
        
        Returns:
            Mean MFCC values (n_mfcc,)
        """
        mfcc = librosa.feature.mfcc(
            y=audio, sr=self.sr, n_mfcc=n_mfcc, 
            n_fft=self.n_fft, hop_length=self.hop_length
        )
        return np.mean(mfcc, axis=1)
    
    def compute_zero_crossing_rate(self, audio: np.ndarray) -> float:
        """
        Compute zero crossing rate.
        Higher values indicate more noisy/sibilant content.
        
        Args:
            audio: Audio signal
        
        Returns:
            Mean zero crossing rate
        """
        zcr = librosa.feature.zero_crossing_rate(audio, hop_length=self.hop_length)
        return np.mean(zcr)
    
    def compute_spectral_bandwidth(self, audio: np.ndarray) -> float:
        """
        Compute spectral bandwidth.
        
        Args:
            audio: Audio signal
        
        Returns:
            Mean spectral bandwidth
        """
        bandwidth = librosa.feature.spectral_bandwidth(
            y=audio, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length
        )
        return np.mean(bandwidth)
    
    def extract_all_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract all features from audio signal.
        
        Args:
            audio: Audio signal
        
        Returns:
            Feature vector (1D numpy array)
        """
        features = []
        
        # Primary feature: Spectral ratio (sibilance indicator)
        features.append(self.compute_spectral_ratio(audio))
        
        # Spectral features
        features.append(self.compute_spectral_centroid(audio))
        features.append(self.compute_spectral_rolloff(audio))
        features.append(self.compute_spectral_bandwidth(audio))
        features.append(self.compute_zero_crossing_rate(audio))
        
        # MFCCs
        mfcc = self.compute_mfcc(audio, n_mfcc=13)
        features.extend(mfcc)
        
        return np.array(features)
    
    def extract_features_windowed(self, audio: np.ndarray, 
                                   window_size: float = 1.0, 
                                   hop_size: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract features from audio using sliding windows.
        
        Args:
            audio: Audio signal
            window_size: Window size in seconds
            hop_size: Hop size in seconds
        
        Returns:
            Tuple of (features_array, timestamps)
        """
        window_samples = int(window_size * self.sr)
        hop_samples = int(hop_size * self.sr)
        
        features_list = []
        timestamps = []
        
        for start in range(0, len(audio) - window_samples + 1, hop_samples):
            end = start + window_samples
            window = audio[start:end]
            
            features = self.extract_all_features(window)
            features_list.append(features)
            timestamps.append(start / self.sr)
        
        return np.array(features_list), np.array(timestamps)
    
    def get_feature_names(self) -> list:
        """
        Get names of all features.
        
        Returns:
            List of feature names
        """
        names = [
            'spectral_ratio',
            'spectral_centroid',
            'spectral_rolloff',
            'spectral_bandwidth',
            'zero_crossing_rate'
        ]
        names.extend([f'mfcc_{i+1}' for i in range(13)])
        return names


if __name__ == "__main__":
    # Test feature extraction
    print("Testing feature extraction...")
    
    # Generate test signal with sibilance-like characteristics
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration))
    
    # Simulate sibilant audio (high-frequency content)
    sibilant_audio = np.sin(2 * np.pi * 6000 * t) + 0.3 * np.sin(2 * np.pi * 8000 * t)
    sibilant_audio += 0.1 * np.random.randn(len(t))  # Add noise
    
    # Simulate non-sibilant audio (low-frequency content)
    non_sibilant_audio = np.sin(2 * np.pi * 200 * t) + 0.5 * np.sin(2 * np.pi * 400 * t)
    
    extractor = AudioFeatureExtractor(sr=sr)
    
    print("\nSibilant audio features:")
    sibilant_features = extractor.extract_all_features(sibilant_audio)
    feature_names = extractor.get_feature_names()
    for name, value in zip(feature_names[:5], sibilant_features[:5]):
        print(f"  {name}: {value:.4f}")
    
    print("\nNon-sibilant audio features:")
    non_sibilant_features = extractor.extract_all_features(non_sibilant_audio)
    for name, value in zip(feature_names[:5], non_sibilant_features[:5]):
        print(f"  {name}: {value:.4f}")
    
    print(f"\nTotal feature dimension: {len(sibilant_features)}")
    print("Feature extraction test complete!")
