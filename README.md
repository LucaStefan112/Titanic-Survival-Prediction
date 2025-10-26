# 🚢 Titanic Survival Prediction

A machine learning project to predict passenger survival on the Titanic using various classification algorithms.

## 📊 Project Overview

This project analyzes the famous Titanic dataset to predict which passengers survived the disaster. It includes:

- **Exploratory Data Analysis (EDA)**: Comprehensive analysis of survival patterns
- **Data Preprocessing**: Robust data cleaning and feature engineering
- **Model Training**: Multiple ML algorithms with cross-validation
- **Prediction Generation**: Automated predictions on test data

## 🎯 Key Features

- ✅ **Unified Preprocessing Pipeline**: Consistent data transformation for train/test
- ✅ **Feature Engineering**: Created meaningful features (FamilySize, IsAlone, etc.)
- ✅ **Multiple Models**: Logistic Regression, Random Forest, Gradient Boosting, SVM
- ✅ **Cross-Validation**: 5-fold CV for robust model evaluation
- ✅ **Model Persistence**: Save/load trained models
- ✅ **Comprehensive Logging**: Detailed output for each step

## 📁 Project Structure

```
Titanic-Survival-Prediction/
│
├── data/                          # Data directory
│   ├── train.csv                  # Original training data
│   ├── test.csv                   # Original test data
│   ├── train_preprocessed.csv     # Cleaned training data
│   ├── test_preprocessed.csv      # Cleaned test data
│   └── results.csv                # Final predictions
│
├── models/                        # Saved models directory
│   ├── best_model.pkl             # Trained model
│   ├── scaler.pkl                 # StandardScaler
│   └── selector.pkl               # VarianceThreshold selector
│
├── preprocessing.py               # Data preprocessing module
├── analysis.py                    # Exploratory data analysis
├── clean.py                       # Data cleaning script
├── train.py                       # Model training pipeline
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd Titanic-Survival-Prediction
```

### 2. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Complete Pipeline

```bash
# Step 1: Explore the data
python analysis.py

# Step 2: Preprocess the data
python clean.py

# Step 3: Train models and generate predictions
python train.py
```

## 📈 Workflow

### 1. Exploratory Data Analysis

Run `analysis.py` to generate insights:

```bash
python analysis.py
```

**Output includes:**
- Overall survival statistics
- Survival rates by passenger class, gender, age, etc.
- Missing value analysis
- Feature distributions

### 2. Data Preprocessing

Run `clean.py` to preprocess both train and test data:

```bash
python clean.py
```

**Preprocessing steps:**
- Fill missing values (Age with median, Embarked with mode)
- Create new features (FamilySize, IsAlone, HasCabin)
- Bin continuous variables (Age, Fare)
- One-hot encode categorical variables
- Drop unnecessary columns

### 3. Model Training

Run `train.py` to train models and generate predictions:

```bash
python train.py
```

**Training pipeline:**
1. Load preprocessed data
2. Remove low-variance features
3. Scale features (for appropriate models)
4. Train multiple models with 5-fold cross-validation
5. Evaluate on validation set
6. Select best model based on F1-score
7. Save model artifacts
8. Generate predictions on test set

## 🎓 Models Used

| Model | Description | Scaling Required |
|-------|-------------|------------------|
| **Logistic Regression** | Linear classification with L2 regularization | ✅ Yes |
| **Random Forest** | Ensemble of 200 decision trees | ❌ No |
| **Gradient Boosting** | Sequential boosting with 200 estimators | ❌ No |
| **SVM** | Support Vector Machine with RBF kernel | ✅ Yes |

## 📊 Performance Metrics

Models are evaluated using:
- **Accuracy**: Overall prediction correctness
- **Precision**: Proportion of correct positive predictions
- **Recall**: Proportion of actual positives identified
- **F1-Score**: Harmonic mean of precision and recall
- **Cross-Validation Score**: 5-fold CV mean and std

## 🔧 Configuration

### Key Parameters

**Preprocessing:**
- Age bins: 10-year intervals (0-10, 10-20, ..., 80-90)
- Fare bins: $20 intervals (0-20, 20-40, ..., 560-580)
- Variance threshold: 0.01 (1%)

**Model Hyperparameters:**
- Random Forest: 200 trees, max_depth=10, min_samples_split=5
- Gradient Boosting: 200 estimators, learning_rate=0.1, max_depth=5
- Logistic Regression: max_iter=2000, solver='liblinear'
- SVM: kernel='rbf', C=1.0

## 📝 Key Insights from EDA

From our exploratory data analysis:

1. **Gender**: Female passengers had ~74% survival rate vs ~19% for males
2. **Passenger Class**: 1st class had ~63% survival vs ~24% for 3rd class
3. **Age**: Children (0-10) had higher survival rates (~61%)
4. **Family Size**: Small families (2-4 members) had better survival rates
5. **Embarkation Port**: Cherbourg (C) passengers had highest survival rate
6. **Cabin**: Passengers with cabin data had higher survival rates

## 🛠️ Advanced Usage

### Using the Preprocessing Module

```python
from preprocessing import preprocess_data, load_data

# Load and preprocess custom data
data = load_data('./data/custom_data.csv')
processed = preprocess_data(data, is_train=False)
```

### Loading Saved Models

```python
import pickle

# Load trained model
with open('./models/gradient_boosting.pkl', 'rb') as f:
    model = pickle.load(f)

# Load preprocessing artifacts
with open('./models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
    
with open('./models/selector.pkl', 'rb') as f:
    selector = pickle.load(f)
```