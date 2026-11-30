# Stanford Probability for AI — Final Project

An applied probability and machine learning project exploring breast cancer classification using the Mammographic Mass Dataset. The project investigates diagnostic indicators, probabilistic modeling, model evaluation, and predictive uncertainty.

Developed as the final project for **Stanford's Probability for AI course**.

---

## Overview

The project explores how probabilistic reasoning and machine learning can be applied to a medical classification problem.

Using mammographic features, the project investigates the prediction of benign versus malignant masses, compares a simple BI-RADS-based diagnostic threshold with Logistic Regression, and evaluates the model using statistical performance metrics.

The project also includes the presentation, video materials, and supporting documentation used to communicate the analysis and findings.

> **Disclaimer:** This is an educational project and is not intended for clinical diagnosis or medical decision-making.

---

## Research Objectives

- Apply probability and statistical reasoning to a real-world dataset.
- Investigate BI-RADS as a diagnostic indicator.
- Develop a Logistic Regression classification model.
- Estimate probabilities rather than relying only on binary predictions.
- Evaluate model performance using multiple metrics.
- Explore uncertainty, confidence, and calibration.
- Compare diagnostic threshold-based classification with machine learning.
- Evaluate the final model using a previously locked test set.

---

## Dataset

The project uses the Mammographic Mass Dataset.

### Features

| Feature  | Description                                         |
| -------- | --------------------------------------------------- |
| BI-RADS  | Breast Imaging Reporting and Data System assessment |
| Age      | Patient age                                         |
| Shape    | Shape of the mass                                   |
| Margin   | Margin characteristics                              |
| Density  | Mass density                                        |
| Severity | Classification target                               |

### Target

- `0` — Benign
- `1` — Malignant

The dataset contains missing values, which were handled during preprocessing.

---

## Methodology

### 1. Data Exploration and Preparation

- Examined the dataset and its feature distributions.
- Investigated missing values.
- Prepared the data for analysis.
- Split the data into development and locked test sets.

### 2. BI-RADS Analysis

Evaluated BI-RADS as a diagnostic indicator using a classification threshold.

Metrics and analyses included:

- Sensitivity
- Specificity
- Precision
- False positives and false negatives
- Likelihood ratios
- ROC-AUC
- Bootstrap confidence intervals

### 3. Logistic Regression

Built a Logistic Regression model using:

- Age
- Shape
- Margin
- Density

The preprocessing pipeline included:

- Median imputation for numerical features.
- Most-frequent imputation for categorical features.
- Numerical feature standardization.
- One-hot encoding for categorical features.

### 4. Model Evaluation

The model was evaluated using 5-fold cross-validation on the development set.

Evaluation metrics included:

- ROC-AUC
- Log-loss
- Brier score
- Accuracy
- Precision
- Sensitivity (Recall)
- Specificity
- F1-score

The final test evaluation used a classification threshold of **0.4**.

---

## Results

### Development Results

| Metric                   |  Value |
| ------------------------ | -----: |
| Cross-validation ROC-AUC | 0.8619 |
| Log-loss                 | 0.4594 |
| Brier score              | 0.1472 |

### Final Test Results

| Metric      |  Value |
| ----------- | -----: |
| Accuracy    | 79.89% |
| Precision   | 76.34% |
| Sensitivity | 81.61% |
| Specificity | 78.43% |
| F1-score    | 78.89% |

### Confusion Matrix

| Actual / Predicted | Benign | Malignant |
| ------------------ | -----: | --------: |
| Benign             |     80 |        22 |
| Malignant          |     16 |        71 |

The model demonstrated its ability to distinguish between benign and malignant cases while balancing sensitivity and specificity.

---

## Repository Structure

```text
pai-final-project/
│
├── app/
│   ├── App.tsx
│   └── flips.json
│
├── dev/
│   └── main.tsx
│
├── thumbnail/
│   ├── thumbnail-template.png
│   └── thumbnail-template.svg
│
├── tools/
│   └── check.mjs
│
├── video/
│   └── VIDEO-SCRIPT.md
│
├── writeup/
│   └── WRITEUP-TEMPLATE.md
│
├── .gitignore
├── AGENTS.md
├── AI-NOTES.md
├── AI-POLICY.md
├── CLAUDE.md
├── GEMINI.md
├── index.html
├── package.json
├── PROMPT.md
├── QWEN.md
├── README.md
├── SOURCES.md
└── vite.config.js
```

### Directory Overview

| Directory / File | Purpose                                          |
| ---------------- | ------------------------------------------------ |
| `app/`           | Main application components and project data     |
| `dev/`           | Development entry point                          |
| `thumbnail/`     | Thumbnail templates and design assets            |
| `tools/`         | Development utilities and validation scripts     |
| `video/`         | Video script and presentation-related materials  |
| `writeup/`       | Written project documentation templates          |
| `AI-NOTES.md`    | AI-assisted development notes                    |
| `AI-POLICY.md`   | AI usage policy                                  |
| `SOURCES.md`     | Project sources and references                   |
| `PROMPT.md`      | Project instructions and prompting documentation |

---

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- TypeScript
- React
- Vite
- Git
- GitHub

---

## Key Takeaways

- Diagnostic thresholds involve trade-offs between sensitivity and specificity.
- Combining multiple features can improve classification compared with relying on a single indicator.
- Probability-based models provide more information than binary predictions alone.
- Metrics such as log-loss and Brier score help evaluate probabilistic predictions.
- Keeping a locked test set helps reduce evaluation bias.
- Model performance must be interpreted carefully, especially in medical applications.

---

## Course

**Stanford — Probability for AI**

Final project applying probabilistic concepts and statistical reasoning to a real-world classification problem.

---

## Author

**Yassin Tarek Ahmed**
Computer & Communications Engineering Student
Alexandria University

GitHub: [@yassin-tarek](https://github.com/yassin-tarek)

---

## Disclaimer

This project is intended for educational purposes only. The model is not clinically validated and must not be used to diagnose, treat, or make medical decisions.
