"""
Titanic Dataset Exploratory Data Analysis
Analyzes survival rates across different features and generates insights.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Tuple


def load_data(file_path: str = './data/train.csv') -> pd.DataFrame:
    """Load the training data."""
    return pd.read_csv(file_path)


def print_section_header(title: str) -> None:
    """Print a formatted section header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def calculate_overall_survival_rate(data: pd.DataFrame) -> float:
    """Calculate the overall survival rate."""
    return (data['Survived'].sum() / len(data)) * 100


def create_survival_table(
    data: pd.DataFrame,
    group_column: str,
    sort_by_survival: bool = False
) -> pd.DataFrame:
    """
    Create a survival analysis table for a given feature.
    
    Args:
        data: Input DataFrame
        group_column: Column name to group by
        sort_by_survival: Whether to sort by survival rate
    
    Returns:
        DataFrame with survival statistics
    """
    # Group by feature and survival status
    survival_table = data.groupby([group_column, 'Survived'], observed=True).size().unstack(fill_value=0)
    survival_table.columns = ['Not Survived', 'Survived']
    
    # Calculate survival rate
    survival_table['Total'] = survival_table['Not Survived'] + survival_table['Survived']
    survival_table['Survival Rate (%)'] = (
        survival_table['Survived'] / survival_table['Total'] * 100
    ).round(2)
    
    # Sort if requested
    if sort_by_survival:
        survival_table = survival_table.sort_values('Survival Rate (%)', ascending=False)
    
    return survival_table


def create_binned_survival_table(
    data: pd.DataFrame,
    column: str,
    bins: range,
    labels: list,
    bin_name: str
) -> pd.DataFrame:
    """
    Create a survival table for a continuous variable with binning.
    
    Args:
        data: Input DataFrame
        column: Column name to bin
        bins: Bin edges
        labels: Bin labels
        bin_name: Name for the binned column
    
    Returns:
        DataFrame with binned survival statistics
    """
    # Filter non-null values and create a copy
    df_subset = data[data[column].notnull()][[column, 'Survived']].copy()
    
    # Create bins
    df_subset[bin_name] = pd.cut(df_subset[column], bins=bins, labels=labels, right=False)
    
    # Create survival table
    return create_survival_table(df_subset, bin_name)


def analyze_categorical_feature(
    data: pd.DataFrame,
    feature: str,
    feature_name: str
) -> None:
    """Analyze and print survival statistics for a categorical feature."""
    print_section_header(f"Survival Analysis: {feature_name}")
    
    # Print null values
    null_count = data[feature].isnull().sum()
    print(f"Missing values: {null_count} ({null_count/len(data)*100:.2f}%)")
    
    # Create and print survival table
    survival_table = create_survival_table(data, feature, sort_by_survival=True)
    print(f"\n{survival_table}")


def analyze_continuous_feature(
    data: pd.DataFrame,
    feature: str,
    feature_name: str,
    bins: range,
    labels: list
) -> None:
    """Analyze and print survival statistics for a continuous feature."""
    print_section_header(f"Survival Analysis: {feature_name}")
    
    # Print null values and basic statistics
    null_count = data[feature].isnull().sum()
    print(f"Missing values: {null_count} ({null_count/len(data)*100:.2f}%)")
    print(f"\nStatistics:")
    print(f"  Min: {data[feature].min():.2f}")
    print(f"  Max: {data[feature].max():.2f}")
    print(f"  Mean: {data[feature].mean():.2f}")
    print(f"  Median: {data[feature].median():.2f}")
    
    # Create and print binned survival table
    bin_name = f"{feature} Group"
    survival_table = create_binned_survival_table(data, feature, bins, labels, bin_name)
    print(f"\n{survival_table}")


def analyze_cabin_feature(data: pd.DataFrame) -> None:
    """Analyze cabin-related features."""
    print_section_header("Survival Analysis: Cabin")
    
    # Print null values
    null_count = data['Cabin'].isnull().sum()
    print(f"Missing values: {null_count} ({null_count/len(data)*100:.2f}%)")
    
    # Filter non-null cabins
    cabin_data = data[data['Cabin'].notnull()][['Cabin', 'Survived']].copy()
    
    # Extract number of cabins and cabin letter
    cabin_data['Number of Cabins'] = cabin_data['Cabin'].str.split().str.len()
    cabin_data['Cabin Letter'] = cabin_data['Cabin'].str.split().str[0].str[0]
    
    # Analyze number of cabins
    print("\n📊 By Number of Cabins:")
    cabin_number_table = create_survival_table(cabin_data, 'Number of Cabins')
    print(cabin_number_table)
    
    # Analyze cabin letter (deck)
    print("\n📊 By Cabin Letter (Deck):")
    cabin_letter_table = create_survival_table(cabin_data, 'Cabin Letter', sort_by_survival=True)
    print(cabin_letter_table)


def generate_summary_insights(data: pd.DataFrame) -> Dict[str, float]:
    """
    Generate key insights from the data.
    
    Returns:
        Dictionary of key statistics
    """
    insights = {
        'Overall Survival Rate': calculate_overall_survival_rate(data),
        'Female Survival Rate': (data[data['Sex']=='female']['Survived'].mean() * 100),
        'Male Survival Rate': (data[data['Sex']=='male']['Survived'].mean() * 100),
        'Class 1 Survival Rate': (data[data['Pclass']==1]['Survived'].mean() * 100),
        'Class 3 Survival Rate': (data[data['Pclass']==3]['Survived'].mean() * 100),
        'Children (<18) Survival Rate': (data[data['Age']<18]['Survived'].mean() * 100),
    }
    return insights


def main():
    """Run the complete exploratory data analysis."""
    # Load data
    print("\n" + "="*70)
    print("  TITANIC DATASET - EXPLORATORY DATA ANALYSIS")
    print("="*70)
    
    data = load_data()
    print(f"\n📊 Dataset loaded: {len(data)} passengers")
    
    # Overall survival rate
    overall_survival = calculate_overall_survival_rate(data)
    print(f"📈 Overall Survival Rate: {overall_survival:.2f}%")
    
    # Analyze categorical features
    analyze_categorical_feature(data, 'Pclass', 'Passenger Class')
    analyze_categorical_feature(data, 'Sex', 'Gender')
    analyze_categorical_feature(data, 'SibSp', 'Siblings/Spouses Aboard')
    analyze_categorical_feature(data, 'Parch', 'Parents/Children Aboard')
    analyze_categorical_feature(data, 'Embarked', 'Port of Embarkation')
    
    # Analyze continuous features with binning
    age_bins = range(0, 100, 10)
    age_labels = [f"{i}-{i+10}" for i in range(0, 90, 10)]
    analyze_continuous_feature(data, 'Age', 'Age', age_bins, age_labels)
    
    fare_bins = range(0, 600, 20)
    fare_labels = [f"{i}-{i+20}" for i in range(0, 580, 20)]
    analyze_continuous_feature(data, 'Fare', 'Fare', fare_bins, fare_labels)
    
    # Analyze cabin
    analyze_cabin_feature(data)
    
    # Generate summary insights
    print_section_header("KEY INSIGHTS SUMMARY")
    insights = generate_summary_insights(data)
    for key, value in insights.items():
        print(f"  • {key}: {value:.2f}%")
    
    print("\n" + "="*70)
    print("  ✓ ANALYSIS COMPLETE")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
