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

The three models were evaluated using the same participant-independent outer evaluation framework across 109 participants.

### 1. Overall Model Performance

The following table presents the training, validation and held-out test performance of the three models.

| Model | Training BA | Validation BA | Test BA | Test Macro F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6231 | 0.5914 | 0.5744 | 0.5743 | 0.6091 |
| XGBoost | 0.7824 | 0.5782 | 0.5566 | 0.5563 | 0.5781 |
| 1D CNN | 0.8329 | 0.7624 | **0.7543** | **0.7541** | **0.8203** |

The 1D CNN achieved the strongest held-out test performance, with a balanced accuracy of **75.43%**, Macro F1-score of **75.41%** and ROC-AUC of **82.03%**.

### 2. Participant-Level Model Performance

Mean performance was also calculated across the 109 held-out participants to examine model performance and variability at the individual participant level.

| Model | Mean Participant BA | SD Participant BA | Mean Participant F1 | Mean Participant AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5751 | 0.0929 | 0.5296 | 0.6404 |
| XGBoost | 0.5560 | 0.0867 | 0.5280 | 0.5910 |
| 1D CNN | **0.7553** | 0.1208 | **0.7442** | **0.8441** |

The 1D CNN maintained the strongest average participant-level performance, although variability across participants remained evident.

### 3. Training and Generalisation Gap Analysis

Differences between training, validation and test balanced accuracy were examined to assess the generalisation behaviour of the models.

| Model | Training BA | Validation BA | Test BA | Train–Validation Gap | Train–Test Gap | Validation–Test Gap |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6231 | 0.5914 | 0.5744 | 0.0317 | 0.0487 | 0.0169 |
| XGBoost | 0.7824 | 0.5782 | 0.5566 | 0.2042 | 0.2258 | 0.0216 |
| 1D CNN | 0.8329 | 0.7624 | 0.7543 | 0.0705 | 0.0786 | 0.0081 |

XGBoost showed the largest training-to-test performance gap (0.2258), while the CNN showed the smallest validation-to-test gap (0.0081). These differences provide a descriptive comparison of performance across the three evaluation stages.

### 4. Participant-Level Performance Distribution

The distribution of performance across individual participants was examined using the mean, standard deviation, minimum, median and maximum values for balanced accuracy, Macro F1 and ROC-AUC.

| Model | Metric | Mean | SD | Minimum | Median | Maximum |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Balanced Accuracy | 0.5751 | 0.0929 | 0.3587 | 0.5563 | 0.8903 |
| Logistic Regression | Macro F1 | 0.5296 | 0.1232 | 0.3182 | 0.5325 | 0.8887 |
| Logistic Regression | ROC-AUC | 0.6404 | 0.1349 | 0.3340 | 0.6349 | 0.9743 |
| XGBoost | Balanced Accuracy | 0.5560 | 0.0867 | 0.3810 | 0.5553 | 0.8231 |
| XGBoost | Macro F1 | 0.5280 | 0.1066 | 0.3284 | 0.5324 | 0.8221 |
| XGBoost | ROC-AUC | 0.5910 | 0.1213 | 0.3972 | 0.5794 | 0.9447 |
| 1D CNN | Balanced Accuracy | 0.7553 | 0.1208 | 0.5000 | 0.7579 | 1.0000 |
| 1D CNN | Macro F1 | 0.7442 | 0.1368 | 0.3284 | 0.7511 | 1.0000 |
| 1D CNN | ROC-AUC | 0.8441 | 0.1247 | 0.4048 | 0.8571 | 1.0000 |

Although the CNN recorded the highest mean performance across the three metrics, its participant-level minimum Macro F1 of 0.3284 indicates that performance was not uniformly strong across all individuals.

### 5. Confusion Matrix and Classification Error Analysis

Classification errors were examined to compare the models' ability to distinguish between left- and right-hand motor imagery.

| Model | Correct Left | Left Predicted Right | Correct Right | Right Predicted Left | Total Errors |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 1,396 | 1,083 | 1,428 | 1,010 | 2,093 |
| XGBoost | 1,453 | 1,026 | 1,285 | 1,153 | 2,179 |
| 1D CNN | **1,820** | **659** | **1,888** | **550** | **1,209** |

The 1D CNN recorded the fewest classification errors, with 1,209 misclassified epochs, compared with 2,093 for Logistic Regression and 2,179 for XGBoost.

### Key Findings

- The 1D CNN achieved the highest held-out test balanced accuracy (75.43%), Macro F1-score (75.41%) and ROC-AUC (82.03%).
- Participant-level evaluation showed stronger average performance for the CNN, with mean balanced accuracy of 75.53% and mean ROC-AUC of 84.41%.
- XGBoost exhibited the largest training-to-test performance gap, suggesting a greater difference between its training performance and performance on unseen participants.
- The CNN recorded the lowest total classification errors across the evaluated epochs.
- Participant-level performance distributions highlighted variability in how well the models generalised across individuals.

Overall, the findings demonstrate differences in the performance of classical machine learning and deep learning approaches for participant-independent EEG motor imagery classification.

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
- Model performance varied across participants.
- The study evaluates motor imagery classification and does not establish clinical or diagnostic validity.

## Conclusion

This project demonstrates an end-to-end approach to EEG motor imagery classification, integrating signal preprocessing, spectral feature extraction and machine learning.

By comparing classical machine learning models with a deep learning approach under participant-independent evaluation, the study explores the potential of data-driven methods for decoding motor imagery from EEG signals.

The findings highlight the stronger performance of the 1D CNN within this evaluation framework while demonstrating the importance of participant-level assessment and further external validation.

## Research Scope

Computational Neuroscience | EEG Signal Processing | Machine Learning | Brain-Computer Interfaces
