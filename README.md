# ES-Classifier: Audio De-esser Detection

An audio classifier that detects whether audio needs de-essing (sibilance reduction). Designed for local training and testing before deployment to Edge Impulse.

## Overview

This project implements a binary classifier using **Spectral-Ratio Detection** to identify sibilance in audio. The classifier analyzes the ratio of high-frequency energy (4k-10kHz) to broadband energy, along with other spectral features, to determine if de-essing is needed.

### Features

- **Spectral Ratio Detection**: Primary feature based on band-pass filtered energy (4k-10kHz) vs broadband energy
- **Additional Features**: Spectral centroid, rolloff, bandwidth, zero-crossing rate, and MFCCs
- **Synthetic Data Generation**: Creates training samples with and without sibilance
- **TensorFlow Lite Export**: Model ready for Edge Impulse BYOM deployment
- **Complete Pipeline**: Data generation → Feature extraction → Training → Inference

## Project Structure

```
es-classifier/
├── data/
│   ├── raw/                    # Raw audio files
│   │   ├── needs_deesser/      # Sibilant audio samples
│   │   └── no_deesser/         # Non-sibilant audio samples
│   └── processed/              # Preprocessed features
├── models/
│   ├── saved_model/            # TensorFlow saved model
│   ├── model.tflite            # TFLite model for Edge Impulse
│   ├── scaler.pkl              # Feature scaler
│   └── feature_names.json      # Feature names
├── src/
│   ├── feature_extraction.py   # Feature extraction
│   ├── generate_data.py        # Synthetic data generation
│   ├── train.py                # Training script
│   ├── inference.py            # Inference script
│   └── utils.py                # Utility functions
├── notebooks/
│   └── exploration.ipynb       # Jupyter notebook for exploration
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

1. **Create virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate Synthetic Data

Generate training samples (5 per class by default):

```bash
cd src
python generate_data.py
```

This creates:
- `data/raw/needs_deesser/`: Audio with sibilance (high-frequency content)
- `data/raw/no_deesser/`: Audio without sibilance (low-frequency content)

### 2. Test Feature Extraction

Verify feature extraction is working:

```bash
cd src
python feature_extraction.py
```

This will display spectral ratio and other features for test signals.

### 3. Train the Model

Train the classifier:

```bash
cd src
python train.py --data-dir ../data/raw --epochs 100 --batch-size 8
```

Options:
- `--data-dir`: Directory containing training data
- `--model-dir`: Directory to save model (default: `../models`)
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size (default: 8)
- `--quantize`: Apply quantization to TFLite model

This will:
- Load audio samples
- Extract features
- Train the neural network
- Evaluate on test set
- Save the model in TensorFlow and TFLite formats

### 4. Run Inference

Test the trained model on audio files:

```bash
cd src
python inference.py --model ../models/model.tflite --scaler ../models/scaler.pkl --audio ../data/raw/needs_deesser/sibilant_001.wav
```

Options:
- `--model`: Path to TFLite model
- `--scaler`: Path to scaler
- `--audio`: Path to audio file or directory
- `--show-features`: Display feature values

Batch processing:
```bash
python inference.py --model ../models/model.tflite --scaler ../models/scaler.pkl --audio ../data/raw/needs_deesser/
```

## Model Architecture

### Input Features (18 dimensions)
1. **Spectral Ratio** (primary): Band-pass energy (4k-10kHz) / Broadband energy
2. **Spectral Centroid**: Center of mass of spectrum
3. **Spectral Rolloff**: Frequency below which 85% of energy is contained
4. **Spectral Bandwidth**: Width of the spectrum
5. **Zero Crossing Rate**: Rate of sign changes
6. **MFCCs (13 coefficients)**: Mel-frequency cepstral coefficients

### Neural Network
- Input layer: 18 features
- Hidden layer 1: 64 neurons (ReLU) + Dropout (0.3)
- Hidden layer 2: 32 neurons (ReLU) + Dropout (0.2)
- Hidden layer 3: 16 neurons (ReLU)
- Output layer: 1 neuron (Sigmoid) → Binary classification

### Training Configuration
- Loss: Binary cross-entropy
- Optimizer: Adam (lr=0.001)
- Metrics: Accuracy, Precision, Recall
- Early stopping: Patience=15 epochs
- Learning rate reduction: Factor=0.5, Patience=5

## Edge Impulse Deployment

### Option 1: Using BYOM (Recommended)

1. **Export TFLite model**:
   - Model file: `models/model.tflite`
   - Input shape: `(1, 18)` - 18 features
   - Output shape: `(1, 1)` - Binary classification

2. **Upload to Edge Impulse**:
   - Go to your Edge Impulse project
   - Navigate to "Create Impulse" → "Add a processing block" → "Custom block"
   - Upload `model.tflite`
   - Configure input: 18 features
   - Configure output: 1 output (probability)

3. **Feature extraction in Edge Impulse**:
   - You'll need to implement the feature extraction in Edge Impulse's DSP block
   - Or preprocess audio on device before sending to model

### Option 2: Using Edge Impulse Audio Classifier

1. Upload your audio samples to Edge Impulse
2. Use their built-in audio processing (MFE/MFCC)
3. Train using their interface

**Note**: Option 1 (BYOM) gives you more control over feature extraction, especially for the spectral-ratio detection.

## Model Performance

The model is trained on synthetic data. Expected performance:
- **Accuracy**: ~90-100% on synthetic data
- **Model size**: ~5-10 KB (TFLite)
- **Inference time**: <1ms on modern hardware

**Important**: For production use, train on real audio data with actual sibilance examples.

## Adding Real Audio Data

To use your own audio data:

1. Create directories:
```bash
mkdir -p data/raw/needs_deesser
mkdir -p data/raw/no_deesser
```

2. Add audio files (WAV format, 16kHz recommended):
   - Place sibilant audio in `data/raw/needs_deesser/`
   - Place non-sibilant audio in `data/raw/no_deesser/`

3. Train as usual:
```bash
cd src
python train.py --data-dir ../data/raw
```

## Methodology

Based on spectral-ratio detection for sibilance:

**R_ratio = E_sib / E_full**

Where:
- **E_sib**: Band-pass filtered energy (4k-10kHz)
- **E_full**: Broadband energy

Higher ratios indicate more sibilance (needs de-essing).

## Troubleshooting

### Import Errors
Make sure you're in the `src/` directory when running scripts, or adjust Python path:
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### Low Accuracy
- Generate more training samples
- Use real audio data instead of synthetic
- Adjust model architecture or hyperparameters

### TFLite Conversion Issues
- Ensure TensorFlow version compatibility
- Try without quantization first
- Check input/output tensor shapes

## Next Steps

1. **Test with real audio**: Replace synthetic data with actual vocal recordings
2. **Data augmentation**: Add pitch shifting, time stretching, noise
3. **Hyperparameter tuning**: Optimize model architecture and training parameters
4. **Deploy to Edge Impulse**: Upload TFLite model using BYOM
5. **On-device testing**: Test on target hardware (e.g., Arduino, ESP32)

## License

MIT License - Feel free to use and modify for your projects.

## References

- Spectral-ratio detection methodology for sibilance detection
- Edge Impulse BYOM documentation: https://docs.edgeimpulse.com/docs/edge-impulse-studio/bring-your-own-model-byom
- TensorFlow Lite: https://www.tensorflow.org/lite
