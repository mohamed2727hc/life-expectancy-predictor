import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import train_test_split
from clean_data.clean_data import cleaning_the_data

def splitting_data(data):
    """
    Splits features and target into train and test sets.
    """
    target_col = 'LifeExpectancy'
    if target_col in data.columns:
        x = data.drop(target_col, axis=1)
        y = data[target_col]
    else:
        x = data
        y = None
    
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

def feature_engineering(X):
    """
    Custom feature engineering step for the WHO dataset.
    Averages PrimarySchoolEnrollmentMale and PrimarySchoolEnrollmentFemale,
    and drops Country.
    """
    X_out = X.copy()
    
    # 1. Combine Primary School Enrollment columns
    if 'PrimarySchoolEnrollmentMale' in X_out.columns and 'PrimarySchoolEnrollmentFemale' in X_out.columns:
        # Calculate mean along columns to handle potential single-sided missing values gracefully
        X_out['PrimarySchoolEnrollment'] = X_out[['PrimarySchoolEnrollmentMale', 'PrimarySchoolEnrollmentFemale']].mean(axis=1)
        X_out = X_out.drop(columns=['PrimarySchoolEnrollmentMale', 'PrimarySchoolEnrollmentFemale'])
    
    # 2. Drop Country column if present (high cardinality)
    if 'Country' in X_out.columns:
        X_out = X_out.drop(columns=['Country'])
        
    return X_out

def get_preprocessor():
    """
    Creates a scikit-learn Pipeline to preprocess the WHO dataset.
    """
    # Numeric columns to impute and scale
    num_cols = [
        'Population', 'Under15', 'Over60', 'FertilityRate', 
        'ChildMortality', 'CellularSubscribers', 'LiteracyRate', 
        'GNI', 'PrimarySchoolEnrollment'
    ]
    
    # Categorical columns to impute and one-hot encode
    cat_cols = ['Region']
    
    # Numerical transformer pipeline
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical transformer pipeline
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine into a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ],
        remainder='drop'
    )
    
    # Build final pipeline including feature engineering
    pipeline = Pipeline(steps=[
        ('feature_engineering', FunctionTransformer(feature_engineering)),
        ('preprocessor', preprocessor)
    ])
    
    return pipeline

def preprocess_data(X_train, X_test):
    """
    Fits the preprocessing pipeline on X_train and transforms both X_train and X_test.
    Returns processed training and testing sets as pandas DataFrames with feature names.
    """
    pipeline = get_preprocessor()
    X_train_processed = pipeline.fit_transform(X_train)
    X_test_processed = pipeline.transform(X_test)
    
    # Retrieve feature names from the preprocessor pipeline
    feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
    
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)
    
    return X_train_df, X_test_df


def run_preprocessing(data_path=None):
    """
    Full preprocessing pipeline for the WHO dataset.
    Steps:
        1. Load raw CSV
        2. Clean the data (imputation, feature engineering of school enrollment)
        3. Split into train / test sets
        4. Apply the sklearn preprocessing pipeline (scaling + encoding)

    Parameters
    ----------
    data_path : str, optional
        Path to WHO.csv. Defaults to 'Data/WHO.csv' relative to project root.

    Returns
    -------
    X_train : pd.DataFrame  — scaled & encoded training features
    X_test  : pd.DataFrame  — scaled & encoded test features
    y_train : pd.Series     — training target (LifeExpectancy)
    y_test  : pd.Series     — test target (LifeExpectancy)
    """
    if data_path is None:
        # Resolve path relative to project root (two levels up from this file)
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_path = os.path.join(base_dir, 'Data', 'WHO.csv')

    # 1. Load raw data
    print(f"Loading data from: {data_path}")
    raw_data = pd.read_csv(data_path)
    print(f"  Raw data shape: {raw_data.shape}")

    # 2. Clean data (imputation + combines school enrollment columns)
    print("Cleaning data...")
    cleaning_the_data(raw_data)
    print(f"  Cleaned data shape: {raw_data.shape}")

    # 3. Split into features / target, then train / test
    print("Splitting data...")
    X_train_raw, X_test_raw, y_train, y_test = splitting_data(raw_data)
    print(f"  X_train: {X_train_raw.shape} | X_test: {X_test_raw.shape}")

    # 4. Apply sklearn preprocessing pipeline
    print("Applying preprocessing pipeline (scaling + encoding)...")
    X_train, X_test = preprocess_data(X_train_raw, X_test_raw)
    print(f"  Preprocessed X_train: {X_train.shape} | X_test: {X_test.shape}")

    return X_train, X_test, y_train, y_test
