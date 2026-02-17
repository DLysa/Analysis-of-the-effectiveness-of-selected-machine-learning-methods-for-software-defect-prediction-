# Interpretable Software Defect Prediction with Ensemble Models across Static and Process Metrics
## Analysis of the effectiveness of selected machine learning methods for Software Defect Prediction

The primary objective of this project is to create a comparative analysis of various machine learning algorithms for software defect prediction. 
Project places a strong emphasis on the in-depth interpretation of results, utilizing Explainable AI techniques (SHAP, LIME and PDP) to uncover 
the root causes of software faults and ensure model transparency. Code generates almost 200 charts, tables and other data providing formats for 
further interpretation. Should be usable with other similar datasets.

## Structure of the project

```text
Analysis-of-the-effectiveness-of-selected-machine-learning-methods-for-software-defect-prediction-/
│
├── data/
│   ├── raw/                  # Raw dataset files (NASA MDP / AEEEM)
│   ├── processed/            # Prepocessed datasets
│
├── src/
│   ├── configs/              # JSON configuration files with optimized hyperparameters
│   │   ├── best_params_nasa_prepared.json
│   │   ├── best_params_aeeem_prepared.json
│   │
|   ├── analysis/                 # Visualization Scripts
│   │   ├── advanced_plots.py     # Statistical tests and curves
│   │   ├── compare_results.py    # ROC curves and performance bar charts
│   │   ├── data_and_features.py  # Correlation heatmaps and class balance
│   │   ├── explainability.py     # XAI - SHAP, LIME, and PDP analysis
│   │   ├── final_showcase.py     # Radar charts and calibration curves
│   │   ├── generate_table.py     # LaTeX table generation
│   │   ├── universality.py       # Cross-dataset generalization analysis
|   |
│   ├── data/                 # Data preprocessing scripts
│   │   ├── prepare_nasa.py
│   │   ├── prepare_aeeem.py
│   │
│   ├── eval/             
│   │   ├── metrics.py        # Metrics
│   ├── experiments/        
│   │   ├── experiments.py    # Execution script for Cross-Validation training
│   │   ├── hyperparam_search.py # Execution for hyperparameter tuning
│   │
│   ├── models/               # Machine Learning logic
│   │   ├── hyperparameter_search.py # GridSearch logic
│   │   ├── model_zoo.py      # Model factory
│   │   ├── training.py       # Training pipeline, SMOTE and XAI
│   │
├── experiments/           
│   ├── results/              # CSV Reports (summary/per_fold) and saved models
│   │   ├── nasa/             # Charts and data tables for NASA
│   │   ├── aeeem/            # Charts and data tables for AEEEM
│
├── venv/                     # Python virtual environment
├── README.md                 # Technical documentation
├── requirements.txt          # Project dependencies 
```


## How to use

### 0. Create environment
```bash
python -m venv venv
```

Activate (Windows)
```bash
.\venv\Scripts\Activate.ps1
```

Activate (Linux/Mac)
```bash
source venv/bin/activate
```

Install dependencies
```bash
pip install -r requirements.txt
```

### 1. Prepare dataset - Insert dataset in data/raw folder (.csv) and use similar command:

```bash
python src/data/prepare_nasa.py --input data/raw/nasa/SDP_dataset.csv --output data/processed/nasa_prepared.csv
python src/data/prepare_aeeem.py --input data/raw/aeeem/AEEEM_combined.csv --output data/processed/aeeem_prepared.csv
```
**Available parameters:**
* `--input` - Path to the raw input CSV file
* `--output` - Destination path for the processed file

### 2. Hyperparameter Tunning

```bash   
python src/experiments/hyperparam_search.py --data data/processed/nasa_prepared.csv --out experiments/hyperparam_search/nasa
python src/experiments/hyperparam_search.py --data data/processed/aeeem_prepared.csv --out experiments/hyperparam_search/aeeem
```
**Available parameters:**
* `--data` - Path to the processed CSV dataset
* `--out` - Output directory for plots
* `--n_iter` - Number of iteration (default 20) 
* `--model` - Run specific model to tune

### 3. Experiments

```bash
python src/experiments/experiments.py --data data/processed/nasa_prepared.csv --params src/configs/best_params_nasa_prepared.json --out experiments/results/nasa --full --clean
python src/experiments/experiments.py --data data/processed/aeeem_prepared.csv --params src/configs/best_params_aeeem_prepared.json --out experiments/results/aeeem --full --clean
```
**Available parameters:**
* `--data` - Path to the process ed CSV dataset
* `--params` - Path to the JSON file with optimized hyperparameters
* `--out` - Output directory for results and models (default: experiments/results/)
* `--n_splits` - Number of Stratified K-Fold splits (default: 5).
* `--models` - Run specific model
* `--quick` - Enables fast mode (mainly use for debugging)
* `--clean `- Removes previous result files

Modes (select one)
* `--full` - Imbalanced and Balanaced data
* `--balance` - Only balanced
* `--xai_Oonly` - Only data for interpreation without overwrting metrics

### 4. Analysis and Visualization
Run any of the scipts using Python 3.11 e.g.:
```bash
   python src/analysis/data_and_features.py
```
 **Available scripts:**
* `advanced_plots.py`     
* `compare_results.py`   
* `data_and_features.py`  
* `explainability.py`  (available parameter `--best_models` for analysis of best 3 models)
* `final_showcase.py`    
* ` generate_table.py `    
* `universality.py`       

### Key Dependencies

| Category | Library | Version |
| :--- | :--- | :--- |
| **Language** | `python` | `3.11` |
| **Core ML**  | `xgboost` | `3.0.4` |
| | `lightgbm` | `4.6.0` |
| |`imbalanced-learn` | `0.14.0` |
| **Deep Learning** | `tensorflow` | `2.18.0` |
| | `torch` | `2.5.0` |
| | `scikit-learn` | `1.6.1` |
| **Explainable AI** | `shap` | `0.46.0` |
| | `lime` | `0.2.0.1` |
| | `sklearn.inspection` | `1.6.1` |
| **Data & Stats** | `pandas` | `2.2.3` |
| | `numpy` | `2.2.0` |
| | `scipy` | `1.14.1` |
| **Tracking** | `mlflow` | `2.19.0` |
