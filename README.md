# Lung-Diseases-Detection

This repository contains a deep-learning-based lung disease detection system using respiratory audio signals. The project focuses on automatic multiclass respiratory sound classification from audio recordings using a hybrid multimodal model that combines mel-spectrogram-based deep learning with handcrafted acoustic features.

The system is designed for research purposes and supports explainable AI analysis using Grad-CAM, Integrated Gradients, and SHAP.

## Project Overview

Respiratory diseases such as Asthma, COPD, Bronchial disease, Pneumonia, and Healthy respiratory conditions can produce different acoustic patterns in breathing sounds. Traditional auscultation depends heavily on clinician experience and may be affected by environmental noise and inter-observer variability.

This project develops an explainable machine-learning framework to classify respiratory audio signals into five categories:

* Asthma
* Bronchial
* COPD
* Healthy
* Pneumonia

The model uses both deep spectro-temporal features and handcrafted acoustic descriptors to improve classification and interpretability.

## Key Features

* Respiratory audio preprocessing
* Mono conversion and resampling
* Band-pass filtering
* Fixed-length audio trimming and padding
* Mel-spectrogram generation
* Handcrafted acoustic feature extraction
* Hybrid CNN--BiLSTM--Attention model
* Late-stage multimodal feature fusion
* Baseline machine-learning comparison
* Ablation study
* Repeated-seed evaluation
* Data-quality and split-robustness sensitivity analysis
* External domain-shift evaluation
* Explainable AI using Grad-CAM, Integrated Gradients, and SHAP

## Model Architecture

The proposed framework contains two main branches:

### 1. Mel-Spectrogram Deep Learning Branch

This branch converts respiratory audio into mel-spectrograms and processes them using:

* Convolutional Neural Network (CNN)
* Bidirectional Long Short-Term Memory Network (BiLSTM)
* Attention mechanism

This branch learns deep spectro-temporal patterns from respiratory audio.

### 2. Handcrafted Acoustic Feature Branch

This branch extracts interpretable acoustic features, including:

* MFCCs
* Zero-crossing rate
* Spectral centroid
* Spectral bandwidth
* Chroma features
* RMS energy
* Spectral rolloff

These features are passed through a dense neural network and fused with the deep-learning branch.

## Dataset

The internal experiments were conducted using the Asthma Detection Dataset Version 2, containing 1,211 respiratory audio recordings across five classes.

| Class     |   Samples |
| --------- | --------: |
| Asthma    |       288 |
| Bronchial |       104 |
| COPD      |       401 |
| Healthy   |       133 |
| Pneumonia |       285 |
| **Total** | **1,211** |

The dataset was split into:

| Split      | Samples |
| ---------- | ------: |
| Training   |     847 |
| Validation |     182 |
| Test       |     182 |

## Preprocessing Pipeline

Each audio recording is processed using the following steps:

1. Load respiratory audio file
2. Convert to mono if needed
3. Resample to 16 kHz
4. Apply 100--2000 Hz band-pass filtering
5. Normalize amplitude
6. Trim or zero-pad to 4 seconds
7. Generate mel-spectrogram
8. Extract handcrafted acoustic features
9. Apply training-only augmentation

## Performance Summary

Across five repeated experiments with different random seeds, the proposed hybrid model achieved:

| Metric            |          Result |
| ----------------- | --------------: |
| Accuracy          | 0.9099 ± 0.0163 |
| Balanced Accuracy | 0.8936 ± 0.0152 |
| Macro F1-score    | 0.8937 ± 0.0177 |
| Macro ROC-AUC     | 0.9867 ± 0.0010 |
| Macro PR-AUC      | 0.9489 ± 0.0044 |

These results represent held-out recording-level performance. The model has not yet been validated as a clinical diagnostic system.

## Explainable AI

The project includes multiple explainability methods:

### Grad-CAM

Used to highlight important spectro-temporal regions in mel-spectrograms that influence model predictions.

### Integrated Gradients

Used to estimate attribution across the mel-spectrogram input.

### SHAP

Used to identify important handcrafted acoustic features contributing to model decisions.

These explanation methods are used for model-behaviour analysis and should not be interpreted as clinically validated biomarkers without expert review.

## Repository Structure

```text
Lung-Diseases-Detection/
│
├── data/                         # Dataset folder or dataset instructions
├── notebooks/                    # Jupyter notebooks for experiments
├── src/                          # Source code
│   ├── preprocessing.py           # Audio preprocessing functions
│   ├── feature_extraction.py      # Mel-spectrogram and handcrafted features
│   ├── model.py                   # Hybrid CNN-BiLSTM-Attention model
│   ├── train.py                   # Training pipeline
│   ├── evaluate.py                # Evaluation script
│   └── xai.py                     # Explainability methods
│
├── results/                      # Metrics, plots, and output files
├── figures/                      # Figures for manuscript and README
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
└── LICENSE                       # License file
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Lung-Diseases-Detection.git
cd Lung-Diseases-Detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

For Windows:

```bash
venv\Scripts\activate
```

For macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Requirements

Main Python libraries used in this project include:

```text
numpy
pandas
librosa
scikit-learn
tensorflow
matplotlib
seaborn
shap
opencv-python
```

## Usage

### Train the model

```bash
python src/train.py
```

### Evaluate the model

```bash
python src/evaluate.py
```

### Run explainability analysis

```bash
python src/xai.py
```

Update the script paths according to your actual repository structure.

## Experimental Components

This repository may include:

* Main hybrid model training
* Baseline machine-learning models
* Ablation experiments
* Repeated-seed experiments
* Sensitivity analysis
* External domain-shift evaluation
* Grad-CAM visualization
* Integrated Gradients visualization
* SHAP feature attribution

## Limitations

This project is intended for research and educational purposes only. The reported results are based on held-out recording-level evaluation. Verified patient-level evaluation, larger multi-center datasets, prospective clinical testing, and expert clinical validation are required before any real-world clinical use.

Important limitations include:

* Single primary development dataset
* Recording-level split instead of verified patient-level split
* Class imbalance
* Possible clipped and duplicate recordings
* Limited external generalization
* XAI outputs not clinically validated

## Disclaimer

This repository does not provide medical advice and should not be used as a standalone diagnostic tool. The model outputs are for research purposes only and require clinical validation before any healthcare deployment.

## Citation

If you use this repository or build upon this work, please cite the related manuscript or repository:

```bibtex
@misc{lung_diseases_detection_audio,
  title={Explainable Multi-Modal Deep Learning for Automatic Detection of Lung Diseases from Respiratory Audio Signals},
  author={Saky, S. M. Asiful Islam and Arefin, Md Saiful and others},
  year={2026},
  note={GitHub repository}
}
```

## Author

Md Saiful Arefin
School of Computing and Informatics
Albukhary International University, Malaysia

## License

This project is released for academic and research use. Please check the repository license file for details.
