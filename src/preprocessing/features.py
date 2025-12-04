import pandas as pd
import numpy as np

def engineer_time_features(df):
    """
    Create temporal features from date column.
    ONLY use features that don't leak future information!
    """
    df = df.copy()
    
    # Basic time features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Cyclical encoding
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_of_month_sin'] = np.sin(2 * np.pi * df['day_of_month'] / 31)
    df['day_of_month_cos'] = np.cos(2 * np.pi * df['day_of_month'] / 31)
    
    # Remove raw time features, keep only cyclical encodings
    df = df.drop(['day_of_week', 'day_of_month', 'month'], axis=1)
    
    return df

def create_sequences(data, target_col, feature_cols, sequence_length=14):
    """
    Create sequences for LSTM input.
    
    Args:
        data: DataFrame with features
        target_col: Column name for target variable
        feature_cols: List of feature column names
        sequence_length: Length of input sequences
    
    Returns:
        X, y arrays for model training
    """
    X, y = [], []
    
    # Remove crime_count from features to prevent leakage
    feature_cols_clean = [col for col in feature_cols if 'crime' not in col.lower()]
    
    for i in range(len(data) - sequence_length):
        X.append(data[feature_cols_clean].iloc[i:i+sequence_length].values)
        y.append(data[target_col].iloc[i+sequence_length])
    
    return np.array(X), np.array(y)