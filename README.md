<p align="center">
  <img src="./EEG%20Motor%20Imagery%20Research%20Banner.png" alt="EEG Motor Imagery Research Banner" width="100%">
</p>

# EEG Motor Imagery Classification Using MNE-Python

### A Machine Learning Approach to Decoding Brain Activity from EEG Signals

## Project Overview

This project investigates the classification of left- and right-hand motor imagery using electroencephalography (EEG) signals and machine learning.

Motor imagery refers to the mental simulation of movement without physically executing it. Although no overt movement occurs, imagining a movement is associated with measurable changes in brain activity.

Using the PhysioNet EEG Motor Movement/Imagery Dataset, this study develops and evaluates machine learning models to distinguish between left-hand and right-hand motor imagery from EEG recordings.

The project combines EEG preprocessing, spectral feature extraction, classical machine learning and deep learning within a participant-independent evaluation framework.

## Research Objectives

- Preprocess EEG recordings using MNE-Python.
- Extract frequency-domain features associated with motor imagery.
- Develop models for binary classification of left- and right-hand motor imagery.
- Compare classical machine learning approaches with a one-dimensional convolutional neural network.
- Evaluate model generalisation to previously unseen participants using Leave-One-Subject-Out (LOSO) evaluation.

## Dataset

**Dataset:** [EEG Motor Movement/Imagery Dataset (EEGMMIDB)](https://physionet.org/content/eegmmidb/1.0.0/)

**Source:** PhysioNet

The selected recordings comprise:

- 109 participants
- 64 EEG channels
- 3 selected recording runs per participant (R04, R08 and R12)
- 4-second EEG epochs
- 4,917 valid epochs after preprocessing

The classification task focuses on:

- T1: Left-hand motor imagery
- T2: Right-hand motor imagery

Resting-state recordings were not included in the binary classification task.

## Methodology

### 1. EEG Preprocessing

EEG recordings were processed using MNE-Python.

The preprocessing workflow included:

- Channel standardisation and montage assignment
- Resampling to 128 Hz
- Band-pass filtering between 1 and 40 Hz
- Event extraction for left- and right-hand motor imagery
- Epoching into 4-second segments
- Quality checks for missing and non-finite values

### 2. Spectral Feature Extraction

Welch's Power Spectral Density (PSD) estimation was used to obtain frequency-domain representations of the EEG signals.

Two frequency bands were examined:

- Mu band: 8–13 Hz
- Beta band: above 13–30 Hz

Log-transformed band-power features were extracted across the 64 EEG channels, producing 128 features per epoch.

### 3. Machine Learning Models

Three classification approaches were evaluated:

| Model | Approach |
|---|---|
| Logistic Regression | Classical machine learning |
| XGBoost | Gradient-boosted decision trees |
| 1D Convolutional Neural Network | Deep learning using EEG time-series data |

### 4. Model Evaluation

A Leave-One-Subject-Out (LOSO) evaluation strategy was implemented.

In each outer evaluation fold, recordings from one participant were reserved for testing, while the remaining participants were used for model development.

A participant-grouped training and validation split was applied within the development data.

This approach was used to assess model performance on participants not encountered during training.

Evaluation metrics included accuracy, balanced accuracy, macro F1-score and ROC-AUC.

## Results

The three models were evaluated using the same participant-independent outer evaluation framework.

The final model comparison, performance metrics and visualisations are presented in the research notebook.

## Tools and Technologies

- Python
- MNE-Python
- NumPy
- Pandas
- SciPy
- Scikit-learn
- XGBoost
- PyTorch
- Matplotlib
- Seaborn

## Project Structure

```text
eeg-motor-imagery-classification/
│
├── EEG_Motor_Imagery_Classification_MNE_Python.ipynb
├── README.md
└── .gitignore
```

## Limitations

- The analysis uses a single publicly available EEG dataset.
- External validation on an independent dataset was not performed.
- EEG recordings may contain residual artefacts despite preprocessing and quality checks.
- Model performance may vary across participants.
- The study evaluates motor imagery classification and does not establish clinical or diagnostic validity.

## Conclusion

This project demonstrates an end-to-end approach to EEG motor imagery classification, integrating signal preprocessing, spectral feature extraction and machine learning.

By comparing classical machine learning models with a deep learning approach under participant-independent evaluation, the study explores the potential of data-driven methods for decoding motor imagery from EEG signals.

## Research Scope

Computational Neuroscience | EEG Signal Processing | Machine Learning | Brain-Computer Interfaces

---

**Research project developed for computational neuroscience portfolio development.**
