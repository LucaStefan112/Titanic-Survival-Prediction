"""
Titanic Survival Prediction - Model Training and Evaluation
Trains multiple models, performs cross-validation, and generates predictions.
"""

import pandas as pd
import numpy as np
import warnings
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
import matplotlib.pyplot as plt

# Suppress numerical warnings (we've handled the root causes)
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Create models directory if it doesn't exist
MODELS_DIR = Path('./models')
MODELS_DIR.mkdir(exist_ok=True)


def load_and_prepare_data(file_path: str = './data/train_preprocessed.csv'):
    """Load and prepare the training data."""
    print("\n" + "="*70)
    print("  LOADING DATA")
    print("="*70)
    
    data = pd.read_csv(file_path)
    print(f"✓ Loaded {len(data)} samples")
    
    # Convert boolean columns to int
    bool_cols = data.select_dtypes(include=['bool']).columns
    if len(bool_cols) > 0:
        data[bool_cols] = data[bool_cols].astype(int)
        print(f"✓ Converted {len(bool_cols)} boolean columns to int")
    
    return data


def split_features_target(data: pd.DataFrame):
    """Split data into features (X) and target (y)."""
    X = data.drop(columns=['Survived'])
    y = data['Survived']
    print(f"✓ Features shape: {X.shape}, Target shape: {y.shape}")
    return X, y


def preprocess_features(X_train, X_test, variance_threshold=0.01):
    """
    Remove low-variance features and scale data.
    
    Returns:
        Tuple of (selector, scaler, X_train_filtered, X_test_filtered, 
                  X_train_scaled, X_test_scaled)
    """
    print("\n" + "="*70)
    print("  FEATURE PREPROCESSING")
    print("="*70)
    
    # Remove zero-variance features
    print(f"\n1️⃣ Removing low-variance features (threshold={variance_threshold})...")
    selector = VarianceThreshold(threshold=variance_threshold)
    X_train_filtered = selector.fit_transform(X_train)
    X_test_filtered = selector.transform(X_test)
    
    n_removed = X_train.shape[1] - X_train_filtered.shape[1]
    print(f"   Before: {X_train.shape[1]} features")
    print(f"   After:  {X_train_filtered.shape[1]} features")
    print(f"   Removed: {n_removed} features")
    
    # Feature scaling
    print(f"\n2️⃣ Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_filtered)
    X_test_scaled = scaler.transform(X_test_filtered)
    print(f"   ✓ Features standardized (mean=0, std=1)")
    
    return selector, scaler, X_train_filtered, X_test_filtered, X_train_scaled, X_test_scaled


def define_models():
    """
    Define models to train.
    
    Returns:
        Dictionary with model configurations
    """
    models = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=2000, solver='liblinear', random_state=42),
            "needs_scaling": True
        },
        "Random Forest": {
            "model": RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                random_state=42
            ),
            "needs_scaling": False
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            "needs_scaling": False
        },
        "SVM": {
            "model": SVC(kernel='rbf', C=1.0, random_state=42),
            "needs_scaling": True
        }
    }
    return models


def train_and_evaluate_models(
    models_config,
    X_train_filtered,
    X_train_scaled,
    X_test_filtered,
    X_test_scaled,
    y_train,
    y_test,
    cv_folds=5
):
    """
    Train all models and evaluate performance.
    
    Returns:
        Dictionary with model results
    """
    print("\n" + "="*70)
    print("  TRAINING AND EVALUATING MODELS")
    print("="*70)
    
    results = {}
    
    for name, config in models_config.items():
        print(f"\n{'─'*70}")
        print(f"  {name}")
        print(f"{'─'*70}")
        
        model = config['model']
        needs_scaling = config['needs_scaling']
        
        # Select appropriate data
        X_train_used = X_train_scaled if needs_scaling else X_train_filtered
        X_test_used = X_test_scaled if needs_scaling else X_test_filtered
        
        # Cross-validation
        print(f"\n1️⃣ Cross-validation ({cv_folds} folds)...")
        cv_scores = cross_val_score(model, X_train_used, y_train, cv=cv_folds, scoring='accuracy')
        print(f"   CV Scores: {[f'{s:.4f}' for s in cv_scores]}")
        print(f"   Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Train model
        print(f"\n2️⃣ Training model...")
        model.fit(X_train_used, y_train)
        print(f"   ✓ Model trained")
        
        # Predictions
        print(f"\n3️⃣ Making predictions...")
        y_pred = model.predict(X_test_used)
        
        # Evaluate
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        print(f"   ✓ Test Accuracy: {acc:.4f}")
        print(f"   ✓ Test F1-Score: {f1:.4f}")
        
        # Store results
        results[name] = {
            'model': model,
            'needs_scaling': needs_scaling,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'accuracy': acc,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report
        }
    
    return results


def print_results_summary(results):
    """Print a formatted summary of all model results."""
    print("\n" + "="*70)
    print("  MODEL PERFORMANCE SUMMARY")
    print("="*70)
    
    for name, metrics in results.items():
        print(f"\n{'─'*70}")
        print(f"  {name}")
        print(f"{'─'*70}")
        print(f"  CV Score:       {metrics['cv_mean']:.4f} (+/- {metrics['cv_std']*2:.4f})")
        print(f"  Test Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Test F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  Precision:      {metrics['classification_report']['1']['precision']:.4f}")
        print(f"  Recall:         {metrics['classification_report']['1']['recall']:.4f}")
        print(f"\n  Confusion Matrix:")
        cm = metrics['confusion_matrix']
        print(f"    [[{cm[0][0]:3d} {cm[0][1]:3d}]")
        print(f"     [{cm[1][0]:3d} {cm[1][1]:3d}]]")


def select_best_model(results):
    """
    Select the best model based on F1-score.
    
    Returns:
        Tuple of (best_model_name, best_model_metrics)
    """
    best_name = max(results.keys(), key=lambda k: results[k]['f1_score'])
    return best_name, results[best_name]


def save_model_artifacts(model, scaler, selector, model_name):
    """Save trained model and preprocessing artifacts."""
    # Save model
    model_path = MODELS_DIR / f'{model_name.lower().replace(" ", "_")}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"   ✓ Model saved: {model_path}")
    
    # Save scaler
    scaler_path = MODELS_DIR / 'scaler.pkl'
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"   ✓ Scaler saved: {scaler_path}")
    
    # Save selector
    selector_path = MODELS_DIR / 'selector.pkl'
    with open(selector_path, 'wb') as f:
        pickle.dump(selector, f)
    print(f"   ✓ Selector saved: {selector_path}")


def make_predictions_on_test_set(
    best_model,
    needs_scaling,
    selector,
    scaler,
    output_path='./data/results.csv'
):
    """Generate predictions for the test set."""
    print("\n" + "="*70)
    print("  GENERATING PREDICTIONS FOR TEST SET")
    print("="*70)
    
    # Load original test data for PassengerId
    test_original = pd.read_csv('./data/test.csv')
    passenger_ids = test_original['PassengerId']
    
    # Load preprocessed test data
    test_data = pd.read_csv('./data/test_preprocessed.csv')
    
    # Convert boolean columns
    test_bool_cols = test_data.select_dtypes(include=['bool']).columns
    if len(test_bool_cols) > 0:
        test_data[test_bool_cols] = test_data[test_bool_cols].astype(int)
    
    # Handle missing values
    if test_data.isnull().sum().sum() > 0:
        missing_count = test_data.isnull().sum().sum()
        print(f"\n⚠️  Found {missing_count} missing values, filling with 0")
        test_data = test_data.fillna(0)
    
    # Align columns with training data
    train_columns = pd.read_csv('./data/train_preprocessed.csv').drop(columns=['Survived']).columns
    
    # Convert boolean columns in train_columns reference
    train_data_ref = pd.read_csv('./data/train_preprocessed.csv').drop(columns=['Survived'])
    bool_cols_ref = train_data_ref.select_dtypes(include=['bool']).columns
    if len(bool_cols_ref) > 0:
        train_columns = train_data_ref.astype({col: int for col in bool_cols_ref}).columns
    
    missing_cols = set(train_columns) - set(test_data.columns)
    extra_cols = set(test_data.columns) - set(train_columns)
    
    # Add missing columns
    for col in missing_cols:
        test_data[col] = 0
        print(f"  + Added missing column: {col}")
    
    # Remove extra columns
    if extra_cols:
        test_data = test_data.drop(columns=list(extra_cols))
        print(f"  - Removed extra columns: {len(extra_cols)}")
    
    # Ensure same column order
    test_data = test_data[train_columns]
    
    # Apply variance threshold
    test_data_filtered = selector.transform(test_data)
    
    # Apply scaling if needed
    if needs_scaling:
        test_data_processed = scaler.transform(test_data_filtered)
    else:
        test_data_processed = test_data_filtered
    
    # Make predictions
    y_pred = best_model.predict(test_data_processed)
    
    # Save results
    results_df = pd.DataFrame({
        'PassengerId': passenger_ids,
        'Survived': y_pred
    })
    results_df.to_csv(output_path, index=False)
    
    print(f"\n✓ Predictions saved to: {output_path}")
    print(f"  Total predictions: {len(y_pred)}")
    print(f"  Predicted survivors: {y_pred.sum()} ({y_pred.sum()/len(y_pred)*100:.1f}%)")


def main():
    """Main training pipeline."""
    print("\n" + "="*70)
    print("  TITANIC SURVIVAL PREDICTION - MODEL TRAINING")
    print("="*70)
    
    # 1. Load and prepare data
    data = load_and_prepare_data()
    X, y = split_features_target(data)
    
    # 2. Split into train/test
    print("\n" + "="*70)
    print("  SPLITTING DATA")
    print("="*70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✓ Training set: {len(X_train)} samples")
    print(f"✓ Test set: {len(X_test)} samples")
    
    # 3. Preprocess features
    selector, scaler, X_train_filtered, X_test_filtered, X_train_scaled, X_test_scaled = \
        preprocess_features(X_train, X_test)
    
    # 4. Define models
    models_config = define_models()
    
    # 5. Train and evaluate
    results = train_and_evaluate_models(
        models_config,
        X_train_filtered,
        X_train_scaled,
        X_test_filtered,
        X_test_scaled,
        y_train,
        y_test
    )
    
    # 6. Print summary
    print_results_summary(results)
    
    # 7. Select best model
    best_model_name, best_metrics = select_best_model(results)
    print("\n" + "="*70)
    print(f"  BEST MODEL: {best_model_name}")
    print("="*70)
    print(f"  F1-Score: {best_metrics['f1_score']:.4f}")
    print(f"  Accuracy: {best_metrics['accuracy']:.4f}")
    
    # 8. Save best model
    print("\n" + "="*70)
    print("  SAVING MODEL ARTIFACTS")
    print("="*70)
    save_model_artifacts(
        best_metrics['model'],
        scaler,
        selector,
        best_model_name
    )
    
    # 9. Generate predictions
    make_predictions_on_test_set(
        best_metrics['model'],
        best_metrics['needs_scaling'],
        selector,
        scaler
    )
    
    print("\n" + "="*70)
    print("  ✓ TRAINING COMPLETE!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
