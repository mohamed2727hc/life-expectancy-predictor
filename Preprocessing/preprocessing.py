import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import train_test_split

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

