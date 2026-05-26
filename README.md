# Clinical Diagnostic Intelligence Suite

## Overview
This repository contains a high-reliability screening backend designed for MedTech applications. It ingests patient health telemetry and physiological datasets to rapidly evaluate disease risk across a battery of classification algorithms.

Unlike standard classification tutorials that rely solely on Accuracy, this engine is optimized for clinical realities. It actively unpacks Confusion Matrices to track **Sensitivity (True Positive Rate)**, ensuring the system prioritizes the reduction of dangerous False Negatives in medical diagnoses.

## Architecture
The system utilizes a decoupled, object-oriented architecture to separate data handling from mathematical execution:

* `master_node.py`: The central orchestrator. Handles data routing, triggers the training suites, and outputs the final clinical metric report.
* `core_modules/`:
    * `data_processor.py`: Automatically splits the data and applies robust Feature Scaling (StandardScaler) across the feature matrix—a mathematical requirement for distance-based models like KNN and SVM.
    * `model_suite.py`: An automated ensemble containing the classification algorithms. 
    * `performance_evaluator.py`: Unravels prediction metrics to calculate both Accuracy and Clinical Sensitivity.

## Integrated Algorithms
The engine simultaneously trains and evaluates patient data against the following models:
1.  Logistic Regression
2.  K-Nearest Neighbors (KNN)
3.  Support Vector Machine (SVM - RBF Kernel)
4.  Naive Bayes (Gaussian)
5.  Decision Tree Classification
6.  Random Forest Ensemble
7.  XGBoost

## Usage

**1. Data Ingestion**
Place your clinical dataset in the `datasets/` directory. The data must be in `.csv` format with the target diagnosis column clearly defined. 

*(Note: The repository includes sample telemetry for Breast Cancer, general Tumors, and Diabetes).*

**2. Configure the Master Node**
Open `master_node.py` and point the engine to your target dataset by updating the file path and the target column string.

```python
# Example Configuration in master_node.py
DATASET_PATH = "datasets/BreastCancer_data.csv"
TARGET_COLUMN = "diagnosis"  # The column representing the health outcome