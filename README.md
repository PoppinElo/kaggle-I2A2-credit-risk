# I2A2 Peru — Bank Credit Risk Evaluation

An end-to-end machine learning project focused on evaluating credit risk for bank loan applicants in Peru.

The project covers the complete modeling workflow, from raw data ingestion and database management to feature engineering, exploratory data analysis, model experimentation, evaluation, and final prediction generation.

The repository is organized around reproducible data processing and model experimentation, with a modular architecture designed to support different feature sets, model families, and evaluation strategies.

---

## 1. Project Overview

The objective is to predict the credit risk associated with bank loan applicants using demographic, financial, and credit-history information.

The target variable is `good_credit_risk`, which indicates whether an applicant represents a good or bad credit risk.

The project follows a structured workflow:

1. **Data ingestion and storage:** Retrieve raw competition data and manage datasets in PostgreSQL.
2. **Data understanding and analysis:** Explore distributions, relationships, missing values, and relevant patterns.
3. **Feature engineering:** Build versioned datasets with progressively developed features.
4. **Model development:** Implement different classification algorithms through a common model interface.
5. **Model experimentation:** Evaluate models through cross-validation and feature ablation.
6. **Model tracking:** Record parameters, metrics, configurations, and artifacts using MLflow.
7. **Final training and prediction:** Train selected models on the complete training dataset and generate Kaggle submissions.

---

## 2. Repository Structure

```text
.
├── configs/
│   ├── datasets/
│   │   ├── processed_v00.yaml
│   │   ├── processed_v01.yaml
│   │   └── processed_v02.yaml
│   ├── experiments/
│   │   ├── ablation/
│   │   └── cross_validation/
│   └── models_for_train/
│
├── data/
│   └── raw/
│
├── docs/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_baseline_modeling.ipynb
│   └── 03_eda_distribucion_gcr_processed_v02.ipynb
│
├── outputs/
│
├── src/
│   ├── database.py
│   ├── etl.py
│   │
│   ├── experiments/
│   │   ├── common.py
│   │   ├── run_cross_validation.py
│   │   ├── run_feature_ablation.py
│   │   └── splitting.py
│   │
│   ├── features/
│   │   ├── registry.py
│   │   └── feature_engineering/
│   │       ├── feature_engineering_v01.py
│   │       └── feature_engineering_v02.py
│   │
│   ├── models/
│   │   ├── base.py
│   │   ├── cores.py
│   │   ├── factory.py
│   │   ├── preprocessing.py
│   │   └── definitions/
│   │       ├── logistic_regression.py
│   │       ├── random_forest.py
│   │       ├── weird_logistic_regression.py
│   │       └── xgboost.py
│   │
│   ├── run_final_training.py
│   └── tracking.py
│
├── inspect_notebook.py
├── README.md
└── requirements.txt
```

### Main components

| Component | Responsibility |
|---|---|
| `configs/datasets/` | Dataset manifests defining processed dataset versions and their configuration. |
| `configs/experiments/` | Configuration files for cross-validation and feature ablation experiments. |
| `configs/models_for_train/` | Configurations for final model training and prediction generation. |
| `src/database.py` | Database connection and PostgreSQL utilities. |
| `src/etl.py` | Data extraction, loading, and retrieval operations. |
| `src/features/` | Feature engineering logic and feature registry. |
| `src/models/` | Base model interface, preprocessing, model cores, factory, and model definitions. |
| `src/experiments/` | Shared experiment utilities, data splitting, cross-validation, and feature ablation. |
| `src/tracking.py` | MLflow tracking utilities. |
| `src/run_final_training.py` | Final model training and Kaggle submission generation. |
| `notebooks/` | Exploratory data analysis and initial modeling investigations. |
| Metabase | SQL-based data exploration, interactive visualizations, and future analytical dashboards. |
| `outputs/` | Generated experiment results, trained models, metadata, and submissions. |

---

## 3. Data Pipeline

Raw competition files are stored locally under `data/raw/`.

The project uses PostgreSQL to manage processed datasets and make them available to downstream experiments.

The data workflow is organized into the following stages:

```text
Kaggle Dataset
      |
      v
  Raw Files
      |
      v
 Data Ingestion
      |
      v
  PostgreSQL
      |
      +----------------------+
      |                      |
      v                      v
  Jupyter                Metabase
  Notebooks              SQL Analysis
      |                  Visualizations
      |                  Dashboards
      |                      |
      +----------+-----------+
                 |
                 v
          Feature Engineering
                 |
                 v
          Versioned Datasets
                 |
                 v
           Model Experiments
                 |
                 v
          MLflow Tracking
                 |
                 v
       Final Training & Submission
```

### Dataset versions

Dataset configurations are maintained independently under `configs/datasets/`.

| Manifest | Description |
|---|---|
| `processed_v00.yaml` | Initial processed dataset version. |
| `processed_v01.yaml` | Dataset version with additional feature engineering. |
| `processed_v02.yaml` | Further processed dataset version used in recent modeling experiments. |

This approach keeps dataset definitions separate from model and experiment configurations.

Processed datasets are stored in PostgreSQL rather than being maintained as local CSV files under `data/processed/`.

---

## 4. Exploratory Data Analysis and Visualization

Exploratory data analysis is conducted using both Python notebooks and Metabase, combining programmatic analysis with interactive data exploration.

The project uses:

- **Jupyter Notebooks:** For statistical analysis, data profiling, feature exploration, and visualization using Python.
- **Metabase:** For querying processed datasets, exploring data distributions, creating visualizations, and developing interactive analytical views.

Metabase connects to the PostgreSQL database, allowing processed datasets to be explored directly without requiring additional data exports.

### Current progress

The analysis workflow currently includes:

- Initial data understanding and exploration.
- Exploratory analysis of the processed dataset, including feature distributions and credit-risk patterns.
- SQL-based exploration and visualizations through Metabase.

### Future development

The next step is to consolidate the most relevant analytical findings into interactive Metabase dashboards.

These dashboards will provide a more structured view of the dataset, its characteristics, and the patterns identified throughout the exploratory analysis.

This integration complements the Python-based analytical workflow and provides an additional layer for communicating data insights.

---

## 5. Feature Engineering

Feature engineering is organized into versioned modules under `src/features/feature_engineering/`.

Each version builds upon the previous dataset version, allowing the evolution of the feature set to remain traceable.

The feature registry in `src/features/registry.py` centralizes the association between feature types and their corresponding transformations.

This makes preprocessing reusable across different model definitions and reduces duplicated transformation logic.

---

## 6. Model Architecture

Models follow a common interface based on scikit-learn estimator conventions.

The architecture separates model behavior, preprocessing, estimator construction, and model instantiation.

| Module | Responsibility |
|---|---|
| `base.py` | Common model interface and training/prediction behavior. |
| `cores.py` | Construction of the underlying classification estimators. |
| `preprocessing.py` | Shared preprocessing components. |
| `definitions/` | Concrete model definitions and their specific configurations. |
| `factory.py` | Model instantiation from declarative configurations. |

### Supported model families

The repository currently includes definitions for:

- Logistic Regression
- Random Forest
- XGBoost
- Custom Logistic Regression variants with model-specific preprocessing.

The common interface allows experiment scripts to work with different models without depending on their internal implementation.

Model configurations define the inputs, parameters, and preprocessing behavior where applicable.

---

## 7. Model Experimentation

Experiments are configuration-driven and implemented under `src/experiments/`.

### Cross-validation

`run_cross_validation.py` evaluates one or multiple models using configured data-splitting strategies.

Supported splitting strategies include:

- Stratified K-Fold
- Stratified Shuffle Split

The same data splits are reused across the models being compared within an experiment, ensuring consistent evaluation conditions.

The workflow records metrics across splits and generates summary results for model comparison.

### Feature ablation

`run_feature_ablation.py` implements backward feature ablation.

The process starts with a baseline feature set and evaluates the impact of removing individual features.

Candidate feature removals are evaluated using the same data splits as the baseline. A removal is accepted or rejected according to the configured selection criterion.

This provides a structured way to investigate feature relevance and simplify model inputs.

### Experiment configuration

Experiment configurations are maintained in:

```text
configs/experiments/
├── ablation/
└── cross_validation/
```

These directories are intentionally left without predefined experiment configurations. New YAML files can be added as experiments are designed.

Both experiment workflows receive their configuration through a YAML file.

Example execution:

```bash
python -m src.experiments.run_cross_validation \
    --config configs/experiments/cross_validation/<experiment>.yaml
```

```bash
python -m src.experiments.run_feature_ablation \
    --config configs/experiments/ablation/<experiment>.yaml
```

---

## 8. Model Evaluation and Tracking

Experiment results are tracked using MLflow.

The tracking workflow records relevant information such as:

- Model parameters.
- Dataset metadata.
- Experiment configuration.
- Evaluation metrics.
- Feature information.
- Generated artifacts.

The main evaluation metrics include:

| Metric | Purpose |
|---|---|
| Average Precision | Evaluate precision-recall performance, particularly relevant for imbalanced classification. |
| ROC-AUC | Measure the model's ability to rank positive and negative observations. |
| Brier Score | Evaluate the quality of predicted probabilities. |
| Balanced Accuracy | Account for performance across both target classes. |
| Precision | Measure the proportion of positive predictions that are correct. |
| Recall | Measure the proportion of actual positive observations identified by the model. |
| F2 Score | Give greater weight to recall than precision. |

Threshold-dependent metrics are evaluated separately from ranking metrics, allowing model performance to be analyzed under different classification thresholds.

MLflow can be accessed locally through:

```bash
mlflow ui --host 127.0.0.1 --port 5000
```

Then open:

```text
http://127.0.0.1:5000
```

---

## 9. Best Performing Models

This section tracks the three strongest model configurations evaluated so far.

It is intended to be updated as new experiments are completed and better configurations are identified.

### Current Top 3

| Rank | Model | Dataset | Selection Criteria | Main Results | Status |
|---|---|---|---|---|---|
| 1 | TBD | TBD | TBD | TBD | Pending |
| 2 | TBD | TBD | TBD | TBD | Pending |
| 3 | TBD | TBD | TBD | TBD | Pending |

### Model details

#### 1. Best Model — TBD

- **Model:** TBD
- **Dataset version:** TBD
- **Feature set:** TBD
- **Hyperparameters:** TBD
- **Evaluation strategy:** TBD
- **Average Precision:** TBD
- **ROC-AUC:** TBD
- **Brier Score:** TBD
- **Precision / Recall / F-score:** TBD
- **Decision threshold:** TBD

**Notes:** Add a brief description of the modeling approach, relevant feature choices, and the reasons this configuration currently ranks first.

#### 2. Second Best Model — TBD

- **Model:** TBD
- **Dataset version:** TBD
- **Feature set:** TBD
- **Evaluation strategy:** TBD
- **Main metrics:** TBD

**Notes:** Describe its strengths and differences compared with the leading model.

#### 3. Third Best Model — TBD

- **Model:** TBD
- **Dataset version:** TBD
- **Feature set:** TBD
- **Evaluation strategy:** TBD
- **Main metrics:** TBD

**Notes:** Describe its main characteristics and relevant trade-offs.

> Model rankings should be based on comparable evaluation conditions. Results from different datasets, splitting strategies, or validation procedures should not be compared as if they came from the same experiment.

---

## 10. Final Model Training and Submission

Once a model configuration has been selected, `src/run_final_training.py` can train the model using the complete training dataset and generate predictions for the competition test dataset.

Model configurations are stored under:

```text
configs/models_for_train/
```

Example execution:

```bash
python -m src.run_final_training \
    --config configs/models_for_train/example_model.yaml
```

The generated artifacts are stored under:

```text
outputs/submissions/
```

These include the trained model, submission CSV, and metadata associated with the training run.

---

## 11. Installation and Setup

### Requirements

- Python 3.10+
- PostgreSQL
- Git

### Clone the repository

```bash
git clone https://github.com/PoppinElo/kaggle-I2A2-credit-risk.git
cd kaggle-I2A2-credit-risk
```

### Create and activate a virtual environment

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure the environment

Create a `.env` file in the project root with the database connection settings required by the project.

Configure PostgreSQL and ensure the database is accessible before running the data ingestion and retrieval workflows.

Do not commit `.env` files or credentials to version control.

### Prepare the data

Place the competition files in `data/raw/`:

```text
data/raw/
├── train.csv
├── test_without_labels.csv
└── sample_submission.csv
```

The raw files are local inputs and are not included in the repository.

Use the ETL and database modules under `src/` to load and retrieve the data.

---

## 12. Dependencies

Main dependencies are listed and version-pinned in `requirements.txt`.

The project relies primarily on:

- pandas and NumPy for data manipulation.
- SQLAlchemy and psycopg2 for PostgreSQL integration.
- scikit-learn for preprocessing, model development, and evaluation.
- XGBoost for gradient boosting models.
- MLflow for experiment tracking.
- Matplotlib and Seaborn for visualization.
- PyYAML for configuration management.
- KaggleHub for Kaggle dataset access.

---

## 13. Reproducibility and Project Organization

Several design principles guide the implementation:

- **Configuration-driven workflows:** Dataset, experiment, and final training configurations are maintained separately from execution logic.
- **Reusable components:** Shared preprocessing, model construction, data splitting, and tracking logic are centralized.
- **Consistent model interfaces:** Different model families can be used through common experiment workflows.
- **Versioned datasets:** Feature engineering changes are organized into explicit dataset versions.
- **Experiment traceability:** Configurations, metrics, and artifacts are recorded through MLflow.
- **Separation of source and generated artifacts:** Code and configurations are maintained in version control, while local datasets and generated outputs remain outside the repository.

These principles make it easier to reproduce experiments, compare modeling approaches, and extend the project without introducing unnecessary dependencies between components.

---

## 14. Future Work

Potential next steps include:

- Expanding the comparison of model families and hyperparameter configurations.
- Evaluating feature engineering alternatives.
- Improving probability calibration and decision-threshold selection.
- Validating selected configurations on independent holdout data.
- Refining the final model selection process.
- Exploring additional monitoring and model reproducibility practices.

---