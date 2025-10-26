"""
Titanic Dataset Preprocessing Module
Provides unified preprocessing functions for both train and test data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional


def load_data(file_path: str) -> pd.DataFrame:
    """Load data from CSV file."""
    try:
        data = pd.read_csv(file_path)
        print(f"✓ Loaded {len(data)} rows from {file_path}")
        return data
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error loading data: {str(e)}")


def handle_missing_values(data: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    
    Args:
        data: Input DataFrame
        is_train: Whether this is training data (for calculating medians/modes)
    
    Returns:
        DataFrame with missing values handled
    """
    df = data.copy()
    
    # Age: fill missing with median
    if df['Age'].isnull().any():
        age_median = df['Age'].median()
        df['Age'] = df['Age'].fillna(age_median)
        print(f"  - Filled {data['Age'].isnull().sum()} missing Age values with median: {age_median:.1f}")
    
    # Embarked: fill missing with mode
    if df['Embarked'].isnull().any():
        embarked_mode = df['Embarked'].mode()[0]
        df['Embarked'] = df['Embarked'].fillna(embarked_mode)
        print(f"  - Filled {data['Embarked'].isnull().sum()} missing Embarked values with mode: {embarked_mode}")
    
    # Fare: fill missing with median (only in test data typically)
    if df['Fare'].isnull().any():
        fare_median = df['Fare'].median()
        df['Fare'] = df['Fare'].fillna(fare_median)
        print(f"  - Filled {data['Fare'].isnull().sum()} missing Fare values with median: {fare_median:.2f}")
    
    return df


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional features from existing columns.
    
    Args:
        data: Input DataFrame
    
    Returns:
        DataFrame with new features
    """
    df = data.copy()
    
    # Cabin features
    df['HasCabin'] = df['Cabin'].notnull().astype(int)
    df['CabinLetter'] = df['Cabin'].fillna('Unknown').str[0]
    
    # Family size
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    
    # Is alone
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Age groups (bins of 10 years)
    age_bins = range(0, 100, 10)
    age_labels = [f"{i}-{i+10}" for i in range(0, 90, 10)]
    df['AgeGroup'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels, right=False)
    
    # Fare groups (bins of 20 units)
    fare_bins = range(0, 600, 20)
    fare_labels = [f"{i}-{i+20}" for i in range(0, 580, 20)]
    df['FareGroup'] = pd.cut(df['Fare'], bins=fare_bins, labels=fare_labels, right=False)
    
    print(f"  - Created {5} new features: HasCabin, CabinLetter, FamilySize, IsAlone, AgeGroup, FareGroup")
    
    return df


def encode_categorical(data: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables.
    
    Args:
        data: Input DataFrame
    
    Returns:
        DataFrame with encoded categorical variables
    """
    df = data.copy()
    
    # Sex: male=0, female=1
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    
    # One-hot encoding for categorical variables
    df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked')
    df = pd.get_dummies(df, columns=['CabinLetter'], prefix='Cabin')
    df = pd.get_dummies(df, columns=['AgeGroup', 'FareGroup'], prefix=['Age', 'Fare'])
    
    print(f"  - Encoded categorical variables")
    
    return df


def drop_unnecessary_columns(data: pd.DataFrame, keep_passenger_id: bool = False) -> pd.DataFrame:
    """
    Drop columns not needed for modeling.
    
    Args:
        data: Input DataFrame
        keep_passenger_id: Whether to keep PassengerId column
    
    Returns:
        DataFrame with unnecessary columns removed
    """
    df = data.copy()
    
    columns_to_drop = ['Name', 'Ticket', 'Cabin']
    if not keep_passenger_id:
        columns_to_drop.append('PassengerId')
    
    df = df.drop(columns=columns_to_drop, errors='ignore')
    
    print(f"  - Dropped columns: {', '.join(columns_to_drop)}")
    
    return df


def preprocess_data(
    data: pd.DataFrame,
    is_train: bool = True,
    keep_passenger_id: bool = False
) -> pd.DataFrame:
    """
    Complete preprocessing pipeline.
    
    Args:
        data: Input DataFrame
        is_train: Whether this is training data
        keep_passenger_id: Whether to keep PassengerId column
    
    Returns:
        Preprocessed DataFrame
    """
    print(f"\n{'='*50}")
    print(f"Preprocessing {'Train' if is_train else 'Test'} Data")
    print(f"{'='*50}")
    
    df = data.copy()
    
    # Step 1: Handle missing values
    print("\n1️⃣ Handling missing values...")
    df = handle_missing_values(df, is_train=is_train)
    
    # Step 2: Create features
    print("\n2️⃣ Creating features...")
    df = create_features(df)
    
    # Step 3: Encode categorical variables
    print("\n3️⃣ Encoding categorical variables...")
    df = encode_categorical(df)
    
    # Step 4: Drop unnecessary columns
    print("\n4️⃣ Dropping unnecessary columns...")
    df = drop_unnecessary_columns(df, keep_passenger_id=keep_passenger_id)
    
    print(f"\n✓ Preprocessing complete! Shape: {df.shape}")
    
    return df


def preprocess_and_save(
    input_path: str,
    output_path: str,
    is_train: bool = True
) -> None:
    """
    Load, preprocess, and save data.
    
    Args:
        input_path: Path to input CSV file
        output_path: Path to output CSV file
        is_train: Whether this is training data
    """
    # Load data
    data = load_data(input_path)
    
    # Preprocess
    processed_data = preprocess_data(data, is_train=is_train, keep_passenger_id=False)
    
    # Save
    processed_data.to_csv(output_path, index=False)
    print(f"\n✓ Saved preprocessed data to {output_path}")


if __name__ == "__main__":
    # Preprocess training data
    preprocess_and_save(
        input_path='./data/train.csv',
        output_path='./data/train_preprocessed.csv',
        is_train=True
    )
    
    # Preprocess test data
    preprocess_and_save(
        input_path='./data/test.csv',
        output_path='./data/test_preprocessed.csv',
        is_train=False
    )

