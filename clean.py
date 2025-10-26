"""
Data Cleaning and Preprocessing Script
Uses the unified preprocessing module to clean train and test data.
Run this script to regenerate preprocessed CSV files.
"""

from preprocessing import preprocess_and_save


def main():
    """Clean and preprocess both train and test datasets."""
    print("\n" + "="*60)
    print("  TITANIC DATA CLEANING & PREPROCESSING")
    print("="*60)
    
    try:
        # Preprocess training data
        print("\n📊 Processing training data...")
        preprocess_and_save(
            input_path='./data/train.csv',
            output_path='./data/train_preprocessed.csv',
            is_train=True
        )
        
        # Preprocess test data
        print("\n📊 Processing test data...")
        preprocess_and_save(
            input_path='./data/test.csv',
            output_path='./data/test_preprocessed.csv',
            is_train=False
        )
        
        print("\n" + "="*60)
        print("  ✓ ALL DATA SUCCESSFULLY PREPROCESSED!")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error during preprocessing: {str(e)}")
        raise


if __name__ == "__main__":
    main()