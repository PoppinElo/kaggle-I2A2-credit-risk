# I2A2 Peru — Bank Credit Risk Evaluation

End-to-end project for credit risk evaluation, covering data ingestion, data transformation, exploratory analysis, feature engineering, predictive modeling, model evaluation, and experiment tracking.

## Overview

This project addresses the **I2A2 Peru — Bank Credit Risk Evaluation** classification problem. Its objective is to predict whether a bank credit applicant represents a good or bad credit risk based on information available in the application.

The work is organized as a data pipeline that connects several stages:

1. **Data ingestion and ETL:** loading, transforming, and organizing raw data into structured datasets.
2. **Data analysis:** examining data quality, distributions, relationships, and potential patterns relevant to credit risk.
3. **Feature engineering:** creating and transforming variables based on exploratory findings and domain assumptions.
4. **Predictive modeling:** building classification models and evaluating alternative feature representations.
5. **Experiment tracking:** recording model configurations, parameters, metrics, and cross-validation results using MLflow.

The project is developed iteratively. Each stage produces inputs and artifacts that support subsequent analysis and experimentation.

## Problem definition

The target variable is `good_credit_risk`:

| Value | Interpretation |
|---|---|
| `0` | Bad credit risk |
| `1` | Good credit risk |

The competition uses the **F-Beta Score with β = 0.5** as its evaluation metric. This metric gives greater weight to precision than recall, reflecting the business cost of classifying a bad-risk applicant as a good-risk applicant.

Consequently, model evaluation considers not only aggregate metrics but also precision, recall, specificity, and the confusion matrix, with particular attention to false positives for class `1`.

## Project workflow

### 1. Data ingestion and ETL

The project uses PostgreSQL to organize processed datasets and provide a consistent source for downstream analysis and modeling.

The ETL components are responsible for loading and preparing the data, while dataset versions make it possible to distinguish between different processing and feature engineering stages.

The current workflow uses the `processed` schema and versioned tables such as:

- `credit_applications_train_v00`
- `credit_applications_train_v01`
- `credit_applications_train_v02`

The Python implementation is located primarily in:

- `src/database.py`
- `src/etl.py`

Database connection parameters are managed through environment variables rather than being stored directly in the source code.

### 2. Exploratory data analysis

The exploratory analysis examines the structure and quality of the original dataset, including:

- Dataset dimensions and variable types.
- Missing values and identifier consistency.
- Target distribution and class imbalance.
- Numerical and categorical variable distributions.
- Relationships between candidate predictors and the target.
- Potential patterns that may inform feature engineering.

The initial training dataset contains 700 observations, with a target distribution of 70% bad-risk cases and 30% good-risk cases.

The analysis is documented in:

- `notebooks/01_data_understanding.ipynb`
- `notebooks/03_eda_distribucion_gcr_processed_v02.ipynb`

### 3. Feature engineering

Feature engineering is developed through successive dataset versions. Transformations are informed by exploratory analysis, semantic interpretation of variables, and hypotheses about potentially useful representations.

The current work includes:

- Ordinal representations for selected categorical variables.
- Binary indicators for specific conditions.
- Grouping and recoding of categorical variables.
- Numerical transformations, including the logarithm of credit amount.
- Alternative representations for variables whose natural ordering is uncertain.

The transformations are implemented in separate modules to keep the different versions explicit and reproducible.

Current implementations:

- `src/feature_engineering/feature_engineering_v01.py`
- `src/feature_engineering/feature_engineering_v02.py`

The resulting datasets are versioned and stored separately in PostgreSQL.

An important consideration throughout this stage is avoiding data leakage. Transformations that estimate parameters from the data must be fitted using only the training portion of each cross-validation fold.

### 4. Predictive modeling

The initial modeling stage uses logistic regression as a baseline. Subsequent experiments investigate whether alternative feature representations improve predictive performance.

The modeling pipeline separates variables into groups according to their intended treatment:

- Numerical variables.
- Ordinal variables.
- Rank-based variables.
- Binary variables.
- Categorical variables.

Preprocessing is incorporated into scikit-learn pipelines so that transformations are fitted within each training fold.

Current model definitions include:

- `src/models/definitions/logistic_regression_01.py`
- `src/models/definitions/logistic_regression_02.py`

The project also contains modules for additional model definitions and shared modeling components.

### 5. Model evaluation and experimentation

Model evaluation is based on stratified cross-validation, using consistent folds to make comparisons between experiments more meaningful.

The evaluation considers:

- F0.5 Score.
- Precision and recall.
- ROC-AUC.
- Average Precision.
- Brier Score.
- Balanced Accuracy.
- Specificity and false positive rate.
- Confusion matrix.

Out-of-fold predictions are also used to examine model performance across different classification thresholds.

The current baseline comparison uses five-fold cross-validation on `processed_v02`.

| Metric | Logistic Regression 01 | Logistic Regression 02 |
|---|---:|---:|
| ROC-AUC | 0.7602 | 0.7703 |
| Average Precision | 0.5781 | 0.5819 |
| F0.5 | 0.5261 | 0.5313 |
| Precision | 0.4966 | 0.5017 |
| Recall | 0.6905 | 0.6952 |
| Brier Score | 0.1970 | 0.1933 |

These values correspond to pooled out-of-fold predictions at a classification threshold of 0.50. The results show a modest improvement in the second feature representation; further experiments are needed to determine whether the difference is stable and meaningful.

The cross-validation workflow is implemented in:

- `src/experiments/run_cross_validation.py`
- `configs/experiments/cross_validation.yaml`

### 6. Experiment tracking and model monitoring

MLflow is used to organize and track modeling experiments.

The tracking workflow records relevant information such as:

- Model configurations and hyperparameters.
- Dataset and feature information.
- Cross-validation metrics.
- Experiment runs and associated artifacts.

This makes it possible to compare experiments, inspect previous results, and maintain a record of the modeling process.

The tracking implementation is located in:

- `src/tracking.py`

At the current stage, the focus is on experiment tracking and evaluation during model development. Monitoring of a deployed model, including production predictions and data or model drift, remains a potential extension of the project.

## Repository structure

```text
.
├── configs/
│   ├── datasets/
│   └── experiments/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_baseline_modeling.ipynb
│   └── 03_eda_distribucion_gcr_processed_v02.ipynb
│
├── src/
│   ├── configs/
│   │   └── datasets/
│   ├── experiments/
│   │   └── run_cross_validation.py
│   ├── feature_engineering/
│   │   ├── feature_engineering_v01.py
│   │   └── feature_engineering_v02.py
│   ├── models/
│   │   ├── cores.py
│   │   └── definitions/
│   ├── database.py
│   ├── etl.py
│   └── tracking.py
│
├── .gitignore
├── inspect_notebook.py
└── requirements.txt
```

Data files, local environment variables, MLflow tracking files, and generated experiment outputs are kept outside version control.

## Setup

### Requirements

- kagglehub==1.0.2
- pandas==2.3.3
- numpy==2.2.6
- scipy==1.15.3

- SQLAlchemy==2.0.44
- psycopg2-binary==2.9.13
- python-dotenv==1.2.2

- scikit-learn==1.7.2

- mlflow==3.14.0

- matplotlib==3.10.6
- seaborn==0.13.2

- PyYAML==6.0.3

- ipython==8.30.0

- jupyterlab==4.4.7

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### 2. Create and activate the Python environment

For example, using Conda:

```bash
conda create -n credit-risk python=3.10
conda activate credit-risk
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root with the database connection parameters:

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=your_db
DB_USER=your_user
DB_PASSWORD=your_password
```

Use your own local credentials. The `.env` file must not be committed to version control.

### 4. Prepare the database

Create the PostgreSQL database and configure the `processed` schema and the required versioned tables according to the ETL workflow.

The raw competition files should be placed in the appropriate local data directory. They are not included in this repository.

## Running experiments

The cross-validation workflow can be launched from the project root:

```bash
python -m src.experiments.run_cross_validation \
    --config configs/experiments/cross_validation.yaml \
    --dataset-manifest src/configs/datasets/processed_v02.yaml
```

The dataset manifest specifies the dataset version used by the experiment. In this example, the workflow uses `processed_v02`.

## MLflow

To inspect locally tracked experiments, launch the MLflow UI from the project root:

```bash
mlflow ui --host 127.0.0.1 --port 5000
```

Then open:

```text
http://127.0.0.1:5000
```

The local tracking interface allows experiment runs, parameters, metrics, and artifacts to be inspected and compared.

## Current status

The project is under active development.

| Component | Status |
|---|---|
| Initial data understanding and EDA | Completed |
| PostgreSQL-based data organization | Implemented |
| Versioned ETL and processed datasets | Implemented |
| Feature engineering versions 01 and 02 | Implemented |
| Logistic regression baselines | Evaluated |
| Cross-validation workflow | Implemented |
| MLflow experiment tracking | Implemented |
| Feature ablation experiments | Next modeling stage |
| Evaluation of additional model families | Pending |
| Production model deployment and monitoring | Future work |

## Future directions

Potential next steps include:

- Systematic feature ablation and comparison of alternative encodings.
- Further evaluation of classification thresholds.
- Comparison with additional classification algorithms.
- More robust uncertainty estimation for model comparisons.
- Model calibration and probability evaluation.
- Automated experiment execution and reporting.
- Deployment and monitoring workflows for a future production setting.

## References

- **Competition:** I2A2 Peru — Bank Credit Risk Evaluation, Kaggle, 2020.
- **Experiment tracking:** MLflow.
- **Data processing and modeling:** Python, pandas, PostgreSQL, and scikit-learn.