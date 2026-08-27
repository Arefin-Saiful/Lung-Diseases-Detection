# Lung-Diseases-Detection

[![Paper](https://img.shields.io/badge/Paper-Life%202026-blue)](https://www.mdpi.com/2075-1729/16/7/1108)
[![DOI](https://img.shields.io/badge/DOI-10.3390%2Flife16071108-blue)](https://doi.org/10.3390/life16071108)
[![Journal](https://img.shields.io/badge/Journal-Life-green)](https://www.mdpi.com/journal/life)

Official research repository accompanying the peer-reviewed publication:

> **Explainable Multi-Modal Deep Learning for Recording-Level Classification of Respiratory Audio Signals Under Internal and Domain-Shift Evaluation**
> Saky, S M Asiful Islam; Arefin, Md Saiful; Islam, Md Rashidul; Islam, Mohammad Saiful; Sumon, Rashadul Islam; Masud, Md Mostafizur Rahman; Lapina, Maria; Babenko, Mikhail; Muthanna, Mohammed
> *Life* **2026**, *16*(7), 1108.
> https://doi.org/10.3390/life16071108

**Published paper:**
https://www.mdpi.com/2075-1729/16/7/1108

---

## Project Overview

This repository contains the source code and computational workflow associated with an explainable multimodal deep-learning framework for **recording-level multiclass classification of respiratory audio signals**.

The framework combines two complementary representations:

1. A deep spectro-temporal branch based on a **CNN–BiLSTM–Attention architecture** operating on mel-spectrograms.
2. A handcrafted acoustic-feature branch containing interpretable respiratory audio descriptors.

The two representations are combined using **late-stage multimodal feature fusion** before classification.

The system classifies respiratory audio recordings into five categories:

* Asthma
* Bronchial
* COPD
* Healthy
* Pneumonia

The project also incorporates explainable AI methods including **Grad-CAM**, **Integrated Gradients**, and **SHAP** to analyse model behaviour and feature attribution.

---

## Published Study

This repository accompanies the following peer-reviewed article:

### Explainable Multi-Modal Deep Learning for Recording-Level Classification of Respiratory Audio Signals Under Internal and Domain-Shift Evaluation

Published in:

**Life, Volume 16, Issue 7, Article 1108, 2026**

### Links

* **Paper:** https://www.mdpi.com/2075-1729/16/7/1108
* **DOI:** https://doi.org/10.3390/life16071108
* **GitHub Repository:** https://github.com/Arefin-Saiful/Lung-Diseases-Detection
* **PubMed ID:** 42514178

---

## Research Objective

Respiratory diseases can produce characteristic acoustic patterns in breathing sounds. However, conventional pulmonary auscultation may be affected by:

* Clinician experience
* Inter-observer variability
* Environmental noise
* Recording-device characteristics
* Short or transient abnormal respiratory events

This project investigates whether deep spectro-temporal representations and interpretable handcrafted acoustic features can be combined within a unified framework for automated respiratory audio classification.

The study additionally evaluates:

* Internal held-out recording-level performance
* Repeated-seed stability
* Classical machine-learning baselines
* Architectural ablation
* Dataset quality
* Calibration behaviour
* Identifier-aware split sensitivity
* External domain shift
* Explainable AI outputs

---

## Key Features

* Respiratory audio preprocessing
* Mono audio standardisation
* Resampling to 16 kHz
* 100–2000 Hz band-pass filtering
* Amplitude normalisation
* Fixed 4-second trimming or zero-padding
* Training-only data augmentation
* Mel-spectrogram generation
* Handcrafted acoustic-feature extraction
* CNN-based spectrogram encoding
* BiLSTM temporal modelling
* Additive attention
* Hybrid multimodal feature fusion
* Classical machine-learning baselines
* Ablation experiments
* Five-seed repeated evaluation
* Dataset quality-control auditing
* Probability calibration analysis
* Identifier-aware sensitivity analysis
* External domain-shift evaluation
* Grad-CAM visualization
* Integrated Gradients attribution
* SHAP feature analysis

---

## Proposed Framework

The proposed system is an explainable hybrid multimodal deep-learning framework for respiratory audio classification.

The pipeline consists of:

```text
Respiratory Audio
        │
        ▼
Audio Preprocessing
        │
        ├───────────────────────────┐
        │                           │
        ▼                           ▼
Mel-Spectrogram              Handcrafted Features
        │                           │
        ▼                           ▼
CNN Encoder                  Dense Encoder
        │                           │
        ▼                           │
BiLSTM                       │
        │                           │
        ▼                           │
Attention                    │
        │                           │
        └──────────────┬────────────┘
                       │
                       ▼
                Late-Stage Fusion
                       │
                       ▼
                Softmax Classifier
                       │
                       ▼
       Asthma / Bronchial / COPD /
             Healthy / Pneumonia
```

Post hoc model interpretation is performed using:

* Grad-CAM
* Integrated Gradients
* SHAP

---

## Model Architecture

### 1. Mel-Spectrogram Deep-Learning Branch

Each preprocessed respiratory recording is converted into a mel-spectrogram.

The final spectrogram representation uses:

* 128 mel bands
* FFT size: 1024
* Hop length: 256
* Sampling rate: 16 kHz
* Input shape: `128 × 251 × 1`

The deep branch contains:

```text
Mel-Spectrogram
      │
      ▼
CNN Feature Encoder
      │
      ▼
BiLSTM
      │
      ▼
Additive Attention
      │
      ▼
Deep Spectro-Temporal Embedding
```

The CNN learns local time-frequency patterns, while the BiLSTM captures sequential dependencies across respiratory sounds.

The attention mechanism assigns different weights to temporal regions before the final deep representation is generated.

---

### 2. Handcrafted Acoustic-Feature Branch

A **74-dimensional handcrafted acoustic feature vector** is extracted from each preprocessed waveform.

The feature set contains:

* 20 MFCC coefficients
* Zero-crossing rate
* Spectral centroid
* Spectral bandwidth
* 12 chroma coefficients
* RMS energy
* Spectral rolloff

Mean and standard-deviation statistics are computed across frames.

The resulting representation consists of:

| Feature Group      | Dimensions |
| ------------------ | ---------: |
| MFCC               |         40 |
| Zero-Crossing Rate |          2 |
| Spectral Centroid  |          2 |
| Spectral Bandwidth |          2 |
| Chroma             |         24 |
| RMS Energy         |          2 |
| Spectral Rolloff   |          2 |
| **Total**          |     **74** |

These descriptors provide interpretable information relating to spectral envelope, airflow irregularity, frequency distribution, harmonic structure, signal energy, and rolloff behaviour.

---

### 3. Multimodal Fusion

The deep spectro-temporal embedding and handcrafted acoustic representation are combined through late-stage concatenation.

```text
Deep Spectro-Temporal Embedding
             +
Handcrafted Acoustic Embedding
             │
             ▼
        Concatenation
             │
             ▼
       Fusion Dense Layer
             │
             ▼
          Softmax
```

The final classifier predicts one of five respiratory categories.

Importantly, the handcrafted branch should be interpreted primarily as a complementary and interpretable acoustic representation rather than as a component guaranteed to improve every predictive metric.

---

## Dataset

Internal development and evaluation were performed using the publicly available:

### Asthma Detection Dataset Version 2

A total of **1,211 WAV respiratory audio recordings** were used.

### Class Distribution

| Class     |   Samples | Percentage |
| --------- | --------: | ---------: |
| Asthma    |       288 |     23.78% |
| Bronchial |       104 |      8.59% |
| COPD      |       401 |     33.11% |
| Healthy   |       133 |     10.98% |
| Pneumonia |       285 |     23.53% |
| **Total** | **1,211** |   **100%** |

The dataset is class-imbalanced, with COPD representing the largest class and Bronchial the smallest.

---

## Dataset Split

The internal dataset was partitioned using a stratified approximately **70/15/15 recording-level split**.

| Class     | Training | Validation | Held-Out Test |     Total |
| --------- | -------: | ---------: | ------------: | --------: |
| Bronchial |       72 |         16 |            16 |       104 |
| Asthma    |      202 |         43 |            43 |       288 |
| COPD      |      281 |         60 |            60 |       401 |
| Healthy   |       93 |         20 |            20 |       133 |
| Pneumonia |      199 |         43 |            43 |       285 |
| **Total** |  **847** |    **182** |       **182** | **1,211** |

The training set was used for model optimisation.

The validation set was used for:

* Model selection
* Learning-rate scheduling
* Early stopping

The held-out test set was used only for final internal recording-level evaluation.

### Important Split Limitation

The dataset filenames contain subject-like identifiers, but these identifiers could not be verified as globally unique patient identifiers.

Therefore, the primary internal results should be interpreted as **recording-level evaluation**, not verified patient-level performance.

---

## Data Quality Audit

A quality-control audit was performed before model development.

The audit examined:

* File readability
* Number of audio channels
* Original sampling rate
* Recording duration
* Very short recordings
* Near-silent recordings
* Low-amplitude recordings
* Clipping
* Exact duplicate files

### Audit Summary

| Audit Item                     |                        Result |
| ------------------------------ | ----------------------------: |
| Unreadable files               |                             0 |
| Channels                       |                      All mono |
| Original sampling rate         | 707 at 44.1 kHz; 504 at 4 kHz |
| Duration range                 |                   0.48–6.00 s |
| Very short recordings (<1.5 s) |                             3 |
| Recordings shorter than 4 s    |                            10 |
| Near-silent recordings         |                             0 |
| Low-peak recordings            |                             0 |
| Excessively clipped recordings |                           171 |
| Exact duplicate pairs          |                            12 |
| Final included recordings      |                         1,211 |

All recordings were retained in the main analysis to preserve the original public dataset composition.

The quality-control findings should be considered when interpreting internal performance.

---

## Preprocessing Pipeline

Each respiratory recording is processed using the following workflow:

1. Load WAV recording
2. Convert to mono when required
3. Resample to **16 kHz**
4. Apply **100–2000 Hz band-pass filtering**
5. Normalize waveform amplitude
6. Standardize the recording to **4 seconds**
7. Trim recordings longer than 4 seconds
8. Zero-pad recordings shorter than 4 seconds
9. Generate mel-spectrogram
10. Extract handcrafted acoustic features
11. Apply augmentation to training samples only

---

## Data Augmentation

Training-only augmentation includes:

* Time stretching
* Pitch shifting
* Additive Gaussian noise

Time stretching uses approximately:

```text
0.9 – 1.1
```

Pitch shifting uses up to:

```text
±2 semitones
```

Augmentation is **not applied** to:

* Validation recordings
* Held-out test recordings
* External domain-shift datasets

---

## Training Configuration

The main Full Hybrid model uses the following training configuration:

| Parameter                       | Configuration                                         |
| ------------------------------- | ----------------------------------------------------- |
| Optimizer                       | AdamW                                                 |
| Initial learning rate           | `3 × 10^-4`                                           |
| Weight decay                    | `1 × 10^-5`                                           |
| Scheduler                       | ReduceLROnPlateau                                     |
| Scheduler factor                | 0.5                                                   |
| Scheduler patience              | 6 epochs                                              |
| Minimum learning rate           | `1 × 10^-6`                                           |
| Batch size                      | 16                                                    |
| Maximum epochs                  | 100                                                   |
| Early stopping patience         | 12                                                    |
| Loss                            | Sparse Categorical Cross-Entropy with label smoothing |
| Label smoothing                 | 0.05                                                  |
| Dropout                         | 0.3–0.4                                               |
| Main deep-model class weighting | Not applied                                           |
| Data split                      | 70/15/15 recording-level                              |
| Repeated seeds                  | 42, 101, 202, 303, 404                                |

---

## Repeated-Seed Evaluation

To evaluate training stability, the Full Hybrid model was trained using five random seeds:

```text
42
101
202
303
404
```

Results are reported as mean ± standard deviation.

---

## Performance Summary

Across five repeated experiments, the Full Hybrid model achieved the following **held-out recording-level test performance**:

| Metric            |              Result |
| ----------------- | ------------------: |
| Accuracy          | **0.9099 ± 0.0163** |
| Balanced Accuracy | **0.8936 ± 0.0152** |
| Macro Precision   | **0.9015 ± 0.0199** |
| Macro Recall      | **0.8936 ± 0.0152** |
| Macro F1-score    | **0.8937 ± 0.0177** |
| Macro ROC-AUC     | **0.9867 ± 0.0010** |
| Macro PR-AUC      | **0.9489 ± 0.0044** |

These values represent internal held-out **recording-level** algorithmic performance.

They should not be interpreted as verified patient-level diagnostic performance or evidence of clinical readiness.

---

## Representative Single-Run Performance

A representative run used for detailed ROC, precision-recall, confusion-matrix, and XAI analyses achieved:

| Metric            | Validation | Held-Out Test |
| ----------------- | ---------: | ------------: |
| Accuracy          |     0.9231 |        0.9231 |
| Balanced Accuracy |     0.9230 |        0.9008 |
| Macro Precision   |     0.9243 |        0.9180 |
| Macro Recall      |     0.9230 |        0.9008 |
| Macro F1-score    |     0.9197 |        0.9074 |
| Macro ROC-AUC     |     0.9795 |        0.9842 |
| Macro PR-AUC      |     0.9408 |        0.9496 |

The repeated-seed results should be used as the primary estimate of model stability rather than relying on the representative run alone.

---

## Evaluation Metrics

The project evaluates model performance using:

### Classification Metrics

* Accuracy
* Balanced accuracy
* Macro precision
* Macro recall
* Macro F1-score
* Macro ROC-AUC
* Macro PR-AUC

### Probability Calibration Metrics

* Expected Calibration Error (ECE)
* Brier score
* Negative Log-Likelihood (NLL)
* Reliability curves

Probability calibration analysis is used to characterise model behaviour and should not be interpreted as evidence that predicted probabilities are clinically actionable.

---

## Baseline Models

Conventional machine-learning baselines are trained using handcrafted acoustic features.

The baseline models include:

* Logistic Regression
* Support Vector Machine with RBF kernel
* Random Forest

These models are evaluated using the same internal training and held-out test partitions.

Balanced class weighting is applied where appropriate.

The baseline analysis is intended to assess the incremental value of the proposed hybrid architecture rather than demonstrate external clinical generalisation.

---

## Ablation Study

The study evaluates several architectural configurations:

### Full Hybrid Model

Includes:

* CNN
* BiLSTM
* Attention
* Handcrafted feature encoder
* Late-stage fusion

### Deep-Only Model

Uses only:

* Mel-spectrogram
* CNN
* BiLSTM
* Attention

### Handcrafted-Only Model

Uses:

* 74-dimensional handcrafted features
* Dense classifier

### CNN-Only Model

Removes:

* BiLSTM
* Attention

and evaluates convolutional feature learning alone.

### No-Attention Model

Retains:

* CNN
* BiLSTM

but removes the additive attention mechanism.

The ablation results indicate that the **deep spectro-temporal branch is the primary contributor to predictive performance**.

The Full Hybrid model provides competitive internal performance together with complementary handcrafted-feature interpretability, but it should not be interpreted as universally superior across every metric.

---

## Explainable AI

The repository incorporates three complementary explainability techniques.

### Grad-CAM

Grad-CAM is applied to the convolutional spectrogram branch to highlight class-discriminative spectro-temporal regions.

It can help identify which regions of a mel-spectrogram contributed strongly to a model prediction.

---

### Integrated Gradients

Integrated Gradients estimates attribution across the mel-spectrogram input.

A zero-valued spectrogram is used as the reference baseline.

The resulting attribution maps provide an additional view of how input time-frequency regions affect model output.

---

### SHAP

SHAP is applied to the handcrafted acoustic-feature branch.

It estimates contributions from features such as:

* MFCCs
* Zero-crossing rate
* Spectral centroid
* Spectral bandwidth
* Chroma
* RMS energy
* Spectral rolloff

### XAI Interpretation

The XAI outputs are intended for **post hoc model-behaviour analysis**.

They have not been independently validated as clinical respiratory biomarkers and should not be interpreted as clinical explanations without expert confirmation.

---

## External Domain-Shift Evaluation

External evaluation was performed **without retraining or fine-tuning** using:

1. ICBHI Respiratory Sound Database
2. RespiratoryDatabase@TR

Because these datasets differ from the internal development dataset in areas such as:

* Recording conditions
* Diagnostic labels
* Population characteristics
* Class distributions
* Acquisition protocols

the experiments are described as **domain-shift evaluations**, rather than conventional clinical external validation.

---

### ICBHI Respiratory Sound Database

Two evaluation settings were investigated.

#### Healthy vs. Disease

ICBHI Healthy recordings were mapped to Healthy, while the remaining diagnostic categories were mapped to Disease.

The evaluation showed:

| Metric              | Recording Level |   Patient Level |
| ------------------- | --------------: | --------------: |
| Accuracy            | 0.9620 ± 0.0000 | 0.7937 ± 0.0000 |
| Balanced Accuracy   | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 |
| Macro F1-score      | 0.4903 ± 0.0000 | 0.4425 ± 0.0000 |
| Disease Sensitivity | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Healthy Specificity | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |

Despite high apparent recording-level accuracy, the model failed to identify Healthy cases in this setting.

This demonstrates substantial cross-dataset distribution shift.

---

### ICBHI Four-Class Evaluation

An overlapping four-class setting using:

* Asthma
* COPD
* Healthy
* Pneumonia

was also evaluated.

| Metric            | Recording Level |   Patient Level |
| ----------------- | --------------: | --------------: |
| Accuracy          | 0.8804 ± 0.0489 | 0.6454 ± 0.0201 |
| Balanced Accuracy | 0.3045 ± 0.0966 | 0.3013 ± 0.1008 |
| Macro F1-score    | 0.2495 ± 0.0267 | 0.2157 ± 0.0235 |

The gap between overall accuracy and class-balanced metrics demonstrates limited cross-dataset transfer.

---

### RespiratoryDatabase@TR

RespiratoryDatabase@TR was used as a secondary COPD-focused external cohort.

Because its labels describe COPD severity rather than the same five diagnostic categories used for internal training, it was not treated as a direct five-class external-validation dataset.

The analysis examined:

* COPD prediction rate
* Mean COPD probability
* Prediction distribution
* COPD severity association
* Spearman correlation
* Kruskal-Wallis testing

These results are used to investigate domain-shift behaviour rather than demonstrate clinical diagnostic validity.

---

## Identifier-Aware Sensitivity Analysis

The primary dataset contains subject-like filename identifiers that could not be confirmed as globally unique patient identifiers.

An identifier-aware sensitivity analysis was therefore performed to investigate the effect of reducing potential source or subject-like overlap.

The identifier-aware results were lower than those from the primary recording-level split.

This finding suggests that recording-level partitioning may produce optimistic internal estimates when subject-like or source-level overlap cannot be completely excluded.

---

## Main Interpretation

The published results support the following interpretation:

* The proposed hybrid model demonstrates strong internal held-out recording-level performance.
* Performance remains relatively stable across five random seeds.
* The deep spectro-temporal branch contributes most strongly to predictive performance.
* The handcrafted branch contributes complementary interpretable acoustic information.
* Multimodal fusion does not consistently outperform all ablation variants across every metric.
* XAI methods improve model transparency but are not substitutes for clinical validation.
* External domain-shift evaluation reveals substantial cross-dataset transfer limitations.
* Recording-level results should not be interpreted as verified patient-level performance.
* Further validation is necessary before clinical deployment.

---

## Repository Structure

```text
Lung-Diseases-Detection/
│
├── data/
│   └── Dataset instructions and local data directories
│
├── notebooks/
│   └── Experimental and exploratory notebooks
│
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── xai.py
│
├── results/
│   ├── Metrics
│   ├── Classification reports
│   ├── Repeated-seed summaries
│   ├── Baseline results
│   ├── Ablation results
│   └── External evaluation outputs
│
├── figures/
│   ├── Performance figures
│   ├── Confusion matrices
│   ├── ROC curves
│   ├── Precision-recall curves
│   ├── Grad-CAM figures
│   ├── Integrated Gradients figures
│   └── SHAP figures
│
├── requirements.txt
├── README.md
└── LICENSE
```

> The exact folder structure may vary slightly depending on the released repository version.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Arefin-Saiful/Lung-Diseases-Detection.git
cd Lung-Diseases-Detection
```

Create a virtual environment:

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### macOS / Linux

```bash
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Requirements

Core Python libraries used by the project include:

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

Exact package versions should be obtained from:

```text
requirements.txt
```

---

## Usage

### Train the Model

```bash
python src/train.py
```

### Evaluate the Model

```bash
python src/evaluate.py
```

### Run Explainability Analysis

```bash
python src/xai.py
```

Update local dataset paths according to your directory configuration before running the scripts.

---

## Experimental Components

Depending on the released scripts and outputs, this repository supports analyses including:

* Main Full Hybrid model training
* Repeated-seed experiments
* Classical machine-learning baselines
* Deep-learning ablation studies
* Dataset quality-control auditing
* Recording-level evaluation
* Identifier-aware sensitivity analysis
* Calibration analysis
* External domain-shift evaluation
* Grad-CAM visualization
* Integrated Gradients visualization
* SHAP feature attribution
* Confusion-matrix analysis
* ROC analysis
* Precision-recall analysis

---

## Data Availability

The datasets used in the published study are publicly available from their respective sources.

### Internal Development Dataset

**Asthma Detection Dataset Version 2**

Kaggle:

https://www.kaggle.com/datasets/mohammedtawfikmusaed/asthma-detection-dataset-version-2

### External Domain-Shift Dataset 1

**ICBHI Respiratory Sound Database**

Kaggle:

https://www.kaggle.com/datasets/vbookshelf/respiratory-sound-database

### External Domain-Shift Dataset 2

**RespiratoryDatabase@TR**

Mendeley Data:

https://data.mendeley.com/datasets/p9z4h98s6j/1

Please consult the respective dataset sources for their licensing, attribution, and usage requirements.

---

## Reproducibility

The repository is intended to support transparency and reproducibility of the computational workflow reported in the published article.

The study includes:

* Standardised preprocessing
* Explicit training configuration
* Fixed data partitions
* Five random-seed experiments
* Baseline comparisons
* Ablation experiments
* Quality-control analysis
* Identifier-aware sensitivity testing
* External domain-shift evaluation
* Explainability analysis

Users attempting reproduction should note that results may vary depending on:

* Python environment
* Package versions
* TensorFlow/CUDA configuration
* GPU hardware
* Random-number implementation
* Dataset download version
* Local preprocessing implementation

For the definitive methodology and interpretation of the experimental results, refer to the published article.

---

## Limitations

The findings should be interpreted within the limitations of the study.

Important limitations include:

* Primary evaluation based on recording-level rather than verified patient-level splitting
* Subject-like identifiers could not be confirmed as globally unique patient identifiers
* Class imbalance in the primary dataset
* Presence of clipped recordings
* Presence of exact duplicate recordings
* Dataset-specific acquisition characteristics
* Limited cross-dataset transfer
* Differences between internal and external diagnostic-label definitions
* External domain shift
* XAI outputs not independently validated by clinical experts
* No prospective clinical validation
* No evidence of readiness for autonomous clinical deployment

Future work should include:

* Verified patient-level datasets
* Larger multi-centre cohorts
* Harmonised disease labels
* Improved duplicate and source control
* Domain adaptation
* Device-robust modelling
* Prospective evaluation
* Expert validation of XAI outputs
* Clinical workflow assessment

---

## Clinical Disclaimer

This repository is provided for **research and educational purposes only**.

The model is **not a medical device** and has not been validated for independent clinical diagnosis.

Predictions generated by the model should not be used to:

* Diagnose respiratory disease
* Replace clinician assessment
* Determine treatment
* Make medical decisions
* Provide emergency medical advice

The reported findings represent algorithmic research performance under the experimental conditions described in the associated publication.

Clinical deployment would require substantially stronger validation, including verified patient-level evaluation, external multicentre testing, prospective studies, expert assessment, regulatory review, and appropriate clinical governance.

---

## Published Paper

For the complete methodology, results, discussion, and study limitations, please refer to:

**Saky, S M Asiful Islam; Arefin, Md Saiful; Islam, Md Rashidul; Islam, Mohammad Saiful; Sumon, Rashadul Islam; Masud, Md Mostafizur Rahman; Lapina, Maria; Babenko, Mikhail; Muthanna, Mohammed.**

**Explainable Multi-Modal Deep Learning for Recording-Level Classification of Respiratory Audio Signals Under Internal and Domain-Shift Evaluation.**

*Life* **2026**, *16*(7), 1108.

### Article

https://www.mdpi.com/2075-1729/16/7/1108

### DOI

https://doi.org/10.3390/life16071108

---

## Citation

If you use this repository, its code, methodology, results, or related materials, please cite the published article.

### BibTeX

```bibtex
@Article{life16071108,
  AUTHOR = {Saky, S M Asiful Islam and Arefin, Md Saiful and Islam, Md Rashidul and Islam, Mohammad Saiful and Sumon, Rashadul Islam and Masud, Md Mostafizur Rahman and Lapina, Maria and Babenko, Mikhail and Muthanna, Mohammed},
  TITLE = {Explainable Multi-Modal Deep Learning for Recording-Level Classification of Respiratory Audio Signals Under Internal and Domain-Shift Evaluation},
  JOURNAL = {Life},
  VOLUME = {16},
  YEAR = {2026},
  NUMBER = {7},
  ARTICLE-NUMBER = {1108},
  URL = {https://www.mdpi.com/2075-1729/16/7/1108},
  PubMedID = {42514178},
  ISSN = {2075-1729},
  DOI = {10.3390/life16071108}
}
```

### Standard Citation

Saky, S.M.A.I.; Arefin, M.S.; Islam, M.R.; Islam, M.S.; Sumon, R.I.; Masud, M.M.R.; Lapina, M.; Babenko, M.; Muthanna, M. **Explainable Multi-Modal Deep Learning for Recording-Level Classification of Respiratory Audio Signals Under Internal and Domain-Shift Evaluation.** *Life* **2026**, *16*, 1108. https://doi.org/10.3390/life16071108

---

## Repository Citation

If you specifically reference the software implementation in addition to the paper, please provide the GitHub repository URL:

```text
https://github.com/Arefin-Saiful/Lung-Diseases-Detection
```

The published journal article should remain the primary scientific citation.

---

## Authors

### Published Article Authors

* S M Asiful Islam Saky
* Md Saiful Arefin
* Md Rashidul Islam
* Mohammad Saiful Islam
* Rashadul Islam Sumon
* Md Mostafizur Rahman Masud
* Maria Lapina
* Mikhail Babenko
* Mohammed Muthanna

### Repository

**Md Saiful Arefin**
School of Computing and Informatics
Albukhary International University
Malaysia

---

## License

This repository is released for academic and research use.

Please refer to the repository's `LICENSE` file for the exact software licensing terms.

The associated journal article is published by MDPI in *Life* under the article's applicable open-access terms.

Dataset use remains subject to the licensing and usage conditions specified by the original dataset providers.

---

## Contact

For questions regarding the source code, implementation, or reproducibility of this repository, please use the repository's GitHub issue system or contact the relevant study authors.

For scientific interpretation, methodology, experimental details, and study limitations, please refer to the published paper:

**Life 2026, 16(7), 1108**

https://doi.org/10.3390/life16071108

---

## Acknowledgment

If this repository contributes to your research, please cite the published article.

The source code associated with the study is publicly available at:

https://github.com/Arefin-Saiful/Lung-Diseases-Detection

Thank you for supporting reproducible and transparent research in explainable AI for respiratory audio analysis.
