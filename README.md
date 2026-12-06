# Breast cancer diagnosis with machine learning

Code for my MSc dissertation, *Artificial Intelligence-Based Breast Cancer Diagnosis: Using Machine Learning Algorithms and Ensemble Techniques to Accurately Classify Breast Cancer in Women* (University of Bradford, 2023, MSc Applied Artificial Intelligence and Data Analytics).

Radiologists can disagree about breast cancer test results, and patients may go through several procedures before they get a firm diagnosis. I wanted to see whether machine learning could give a consistent second opinion from Fine Needle Aspirate (FNA) results.

## What the code does

1. Explores the data: summary statistics, missing values, diagnosis split, correlations and histograms of each measurement.
2. Trains six classifiers on an 80/20 train/test split: support vector machine (SVM), logistic regression, k-nearest neighbours, a neural network (MLP), naive Bayes and random forest.
3. Combines the best four (SVM, logistic regression, naive Bayes and the neural network) in a hard-voting ensemble.
4. Fits a two-cluster Gaussian mixture model to the ensemble's predictions, to give a measure of how close a new case is to the typical malignant or benign case.
5. Opens a simple desktop interface where you enter the 30 measurements for a new case. It returns a classification, a similarity score and a chart comparing the case with the average of its cluster.

## Data

The Wisconsin Diagnostic Breast Cancer dataset: 30 measurements from FNA images for 569 women, of whom 212 had a malignant tumour and 357 a benign one. If `data1.csv` is not in the folder, the script loads the same dataset from scikit-learn.

## Results (test set, 114 cases)

| Model | Accuracy (%) | F1 score (%) | Precision (%) |
|---|---|---|---|
| Ensemble (SVM, LR, NB, MLP) | 98.25 | 97.62 | 100.00 |
| SVM | 97.37 | 96.47 | 97.62 |
| Logistic regression | 97.37 | 96.47 | 97.62 |
| Neural network (MLP) | 96.49 | 95.35 | 95.35 |
| Naive Bayes | 96.49 | 95.24 | 97.56 |
| Random forest | 96.49 | 95.24 | 97.56 |
| k-nearest neighbours | 94.74 | 93.02 | 93.02 |

The ensemble classified all 71 benign test cases correctly and 41 of the 43 malignant cases. The random forest figures differ slightly from the dissertation (95.61% accuracy) because the model now uses a fixed random seed.

## How to run it

```bash
pip install -r requirements.txt
python breast_cancer.py            # full analysis, then the desktop interface
python breast_cancer.py --no-gui   # analysis only
```

The interface expects standardised values (roughly -3 to 3), the same scale the models were trained on.

## Limitations

- The dataset is small and comes from one US hospital, so the models would need testing on UK data before any real use.
- Results come from a single train/test split. Cross-validation would give a more reliable estimate.
- The clustering model is fitted on the 114 test cases, so the interface's similarity score is a rough guide rather than a validated probability.
- This is a research prototype, not a medical device.

## Changes since submission (2026)

- Removed line numbers that had been pasted into the code, so the script now runs.
- Linked each Gaussian mixture cluster to the diagnosis the ensemble predicted most often in it. Cluster numbers are arbitrary, so the original code could label the clusters the wrong way round.
- Fixed a plotting error in the results window and made the background image optional.
- Added a fallback to the scikit-learn copy of the dataset, fixed random seeds, `requirements.txt` and an `--no-gui` option.
