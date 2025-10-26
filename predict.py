"""
Prediction script using saved model artifacts.
Use this to make predictions without retraining.
"""

import pandas as pd
import pickle
from pathlib import Path
import argparse


def load_model_artifacts(models_dir='./models', model_name='gradient_boosting'):
    """Load saved model, scaler, and selector."""
    models_path = Path(models_dir)
    
    # Load model
    model_file = models_path / f'{model_name}.pkl'
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    
    with open(model_file, 'rb') as f:
        model = pickle.load(f)
    print(f"✓ Loaded model: {model_file}")
    
    # Load scaler
    scaler_file = models_path / 'scaler.pkl'
    with open(scaler_file, 'rb') as f:
        scaler = pickle.load(f)
    print(f"✓ Loaded scaler: {scaler_file}")
    
    # Load selector
    selector_file = models_path / 'selector.pkl'
    with open(selector_file, 'rb') as f:
        selector = pickle.load(f)
    print(f"✓ Loaded selector: {selector_file}")
    
    return model, scaler, selector


def preprocess_test_data(test_data, train_columns, selector, scaler, needs_scaling=False):
    """Preprocess test data using saved artifacts."""
    # Convert boolean columns
    bool_cols = test_data.select_dtypes(include=['bool']).columns
    if len(bool_cols) > 0:
        test_data[bool_cols] = test_data[bool_cols].astype(int)
    
    # Handle missing values
    if test_data.isnull().sum().sum() > 0:
        print(f"⚠️  Filling {test_data.isnull().sum().sum()} missing values")
        test_data = test_data.fillna(0)
    
    # Align columns
    missing_cols = set(train_columns) - set(test_data.columns)
    extra_cols = set(test_data.columns) - set(train_columns)
    
    for col in missing_cols:
        test_data[col] = 0
    
    if extra_cols:
        test_data = test_data.drop(columns=list(extra_cols))
    
    # Ensure same order
    test_data = test_data[train_columns]
    
    # Apply transformations
    test_data_filtered = selector.transform(test_data)
    
    if needs_scaling:
        test_data_processed = scaler.transform(test_data_filtered)
    else:
        test_data_processed = test_data_filtered
    
    return test_data_processed


def make_predictions(
    test_preprocessed_path='./data/test_preprocessed.csv',
    test_original_path='./data/test.csv',
    train_preprocessed_path='./data/train_preprocessed.csv',
    models_dir='./models',
    model_name='gradient_boosting',
    needs_scaling=False,
    output_path='./data/predictions.csv'
):
    """
    Make predictions using saved model.
    
    Args:
        test_preprocessed_path: Path to preprocessed test data
        test_original_path: Path to original test data (for PassengerId)
        train_preprocessed_path: Path to preprocessed training data (for column reference)
        models_dir: Directory containing saved models
        model_name: Name of the model to use
        needs_scaling: Whether the model needs scaled features
        output_path: Where to save predictions
    """
    print("\n" + "="*70)
    print("  MAKING PREDICTIONS WITH SAVED MODEL")
    print("="*70)
    
    # Load model artifacts
    print("\n1️⃣ Loading model artifacts...")
    model, scaler, selector = load_model_artifacts(models_dir, model_name)
    
    # Load data
    print("\n2️⃣ Loading data...")
    test_original = pd.read_csv(test_original_path)
    test_data = pd.read_csv(test_preprocessed_path)
    train_data = pd.read_csv(train_preprocessed_path)
    
    passenger_ids = test_original['PassengerId']
    train_columns = train_data.drop(columns=['Survived']).columns
    
    # Convert train boolean columns for reference
    bool_cols = train_data.select_dtypes(include=['bool']).columns
    if len(bool_cols) > 0:
        train_columns = train_data.drop(columns=['Survived']).astype({col: int for col in bool_cols}).columns
    
    print(f"   Test samples: {len(test_data)}")
    
    # Preprocess
    print("\n3️⃣ Preprocessing test data...")
    test_processed = preprocess_test_data(
        test_data,
        train_columns,
        selector,
        scaler,
        needs_scaling
    )
    
    # Predict
    print("\n4️⃣ Making predictions...")
    predictions = model.predict(test_processed)
    
    # Save
    print("\n5️⃣ Saving predictions...")
    results_df = pd.DataFrame({
        'PassengerId': passenger_ids,
        'Survived': predictions
    })
    results_df.to_csv(output_path, index=False)
    
    print(f"   ✓ Saved to: {output_path}")
    print(f"   Total predictions: {len(predictions)}")
    print(f"   Predicted survivors: {predictions.sum()} ({predictions.sum()/len(predictions)*100:.1f}%)")
    
    print("\n" + "="*70)
    print("  ✓ PREDICTIONS COMPLETE!")
    print("="*70 + "\n")
    
    return results_df


def main():
    """Main function with CLI support."""
    parser = argparse.ArgumentParser(description='Make predictions using saved model')
    parser.add_argument('--model', type=str, default='gradient_boosting',
                        help='Model name (default: gradient_boosting)')
    parser.add_argument('--scaling', action='store_true',
                        help='Use feature scaling (required for Logistic Regression and SVM)')
    parser.add_argument('--output', type=str, default='./data/predictions.csv',
                        help='Output file path (default: ./data/predictions.csv)')
    
    args = parser.parse_args()
    
    make_predictions(
        model_name=args.model,
        needs_scaling=args.scaling,
        output_path=args.output
    )


if __name__ == "__main__":
    main()

