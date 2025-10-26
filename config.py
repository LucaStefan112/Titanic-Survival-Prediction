"""
Configuration file for Titanic Survival Prediction project.
Centralizes hyperparameters, paths, and settings.
"""

from pathlib import Path

# ============================================================================
# PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'

# Data files
TRAIN_RAW = DATA_DIR / 'train.csv'
TEST_RAW = DATA_DIR / 'test.csv'
TRAIN_PREPROCESSED = DATA_DIR / 'train_preprocessed.csv'
TEST_PREPROCESSED = DATA_DIR / 'test_preprocessed.csv'
RESULTS_FILE = DATA_DIR / 'results.csv'
GENDER_SUBMISSION = DATA_DIR / 'gender_submission.csv'

# ============================================================================
# PREPROCESSING PARAMETERS
# ============================================================================

# Age binning
AGE_BINS = {
    'bins': list(range(0, 100, 10)),  # [0, 10, 20, ..., 90]
    'labels': [f"{i}-{i+10}" for i in range(0, 90, 10)]
}

# Fare binning
FARE_BINS = {
    'bins': list(range(0, 600, 20)),  # [0, 20, 40, ..., 580]
    'labels': [f"{i}-{i+20}" for i in range(0, 580, 20)]
}

# Missing value strategies
MISSING_VALUE_STRATEGIES = {
    'Age': 'median',
    'Embarked': 'mode',
    'Fare': 'median',
    'Cabin': 'indicator'  # Create HasCabin feature
}

# Feature engineering
FEATURE_ENGINEERING = {
    'create_family_size': True,
    'create_is_alone': True,
    'create_has_cabin': True,
    'extract_cabin_letter': True,
    'create_age_groups': True,
    'create_fare_groups': True
}

# ============================================================================
# MODEL TRAINING PARAMETERS
# ============================================================================

# Train/test split
TRAIN_TEST_SPLIT = {
    'test_size': 0.2,
    'random_state': 42,
    'stratify': True
}

# Cross-validation
CROSS_VALIDATION = {
    'n_folds': 5,
    'scoring': 'accuracy',
    'random_state': 42
}

# Feature selection
FEATURE_SELECTION = {
    'variance_threshold': 0.01,  # Remove features with < 1% variance
    'remove_correlated': False,
    'correlation_threshold': 0.95
}

# Feature scaling
FEATURE_SCALING = {
    'method': 'standard',  # 'standard', 'minmax', 'robust'
    'with_mean': True,
    'with_std': True
}

# ============================================================================
# MODEL HYPERPARAMETERS
# ============================================================================

LOGISTIC_REGRESSION_PARAMS = {
    'max_iter': 2000,
    'solver': 'liblinear',
    'C': 1.0,
    'penalty': 'l2',
    'random_state': 42
}

RANDOM_FOREST_PARAMS = {
    'n_estimators': 200,
    'max_depth': 10,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'random_state': 42,
    'n_jobs': -1
}

GRADIENT_BOOSTING_PARAMS = {
    'n_estimators': 200,
    'learning_rate': 0.1,
    'max_depth': 5,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'subsample': 0.8,
    'random_state': 42
}

SVM_PARAMS = {
    'kernel': 'rbf',
    'C': 1.0,
    'gamma': 'scale',
    'random_state': 42
}

XGBOOST_PARAMS = {
    'n_estimators': 200,
    'max_depth': 5,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}

# Model configuration
MODELS_CONFIG = {
    'Logistic Regression': {
        'params': LOGISTIC_REGRESSION_PARAMS,
        'needs_scaling': True,
        'enabled': True
    },
    'Random Forest': {
        'params': RANDOM_FOREST_PARAMS,
        'needs_scaling': False,
        'enabled': True
    },
    'Gradient Boosting': {
        'params': GRADIENT_BOOSTING_PARAMS,
        'needs_scaling': False,
        'enabled': True
    },
    'SVM': {
        'params': SVM_PARAMS,
        'needs_scaling': True,
        'enabled': True
    }
}

# Model selection criteria
MODEL_SELECTION = {
    'metric': 'f1_score',  # 'accuracy', 'f1_score', 'roc_auc'
    'higher_is_better': True
}

# ============================================================================
# HYPERPARAMETER TUNING
# ============================================================================

HYPERPARAMETER_TUNING = {
    'enabled': False,
    'method': 'grid',  # 'grid', 'random', 'bayesian'
    'n_iter': 50,  # For random search
    'cv_folds': 3,
    'scoring': 'f1',
    'n_jobs': -1
}

# Grid search spaces for each model
PARAM_GRIDS = {
    'Random Forest': {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    },
    'Gradient Boosting': {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'subsample': [0.6, 0.8, 1.0]
    }
}

# ============================================================================
# LOGGING AND OUTPUT
# ============================================================================

LOGGING = {
    'level': 'INFO',  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'save_to_file': False,
    'log_file': 'training.log'
}

OUTPUT = {
    'save_models': True,
    'save_predictions': True,
    'save_metrics': True,
    'verbose': True
}

# ============================================================================
# ANALYSIS PARAMETERS
# ============================================================================

ANALYSIS = {
    'create_visualizations': False,
    'save_plots': False,
    'plots_dir': PROJECT_ROOT / 'plots',
    'figure_dpi': 300,
    'figure_format': 'png'
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_model_params(model_name):
    """Get parameters for a specific model."""
    return MODELS_CONFIG.get(model_name, {}).get('params', {})


def get_enabled_models():
    """Get list of enabled model names."""
    return [name for name, config in MODELS_CONFIG.items() if config.get('enabled', True)]


def needs_scaling(model_name):
    """Check if a model needs feature scaling."""
    return MODELS_CONFIG.get(model_name, {}).get('needs_scaling', False)


if __name__ == "__main__":
    print("Configuration loaded successfully!")
    print(f"\nProject root: {PROJECT_ROOT}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Models directory: {MODELS_DIR}")
    print(f"\nEnabled models: {get_enabled_models()}")

