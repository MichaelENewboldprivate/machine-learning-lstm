import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pickle

from src.preprocessing.load_data import load_and_filter_data, aggregate_daily_counts
from src.preprocessing.features import engineer_time_features, create_sequences
from src.models.lstm_model import build_lstm_model, train_model

# Configuration
DATA_PATH = 'data/raw/Crime_Data_from_2020_to_Present.csv'
YEARS_TO_KEEP = None 
SEQUENCE_LENGTH = 30 
LSTM_UNITS = 128
EPOCHS = 100 
BATCH_SIZE = 64

def main():
    print("="*50)
    print("LSTM Crime Forecasting - Training Pipeline")
    print("="*50)
    
    # 1. Load and aggregate data
    print("\n[1/6] Loading and filtering data...")
    df_features = pd.read_csv('data/processed/daily_features_clean.csv')
    df_features['date'] = pd.to_datetime(df_features['date'])
    
    # Save processed data
    # df_features.to_csv('data/processed/daily_features.csv', index=False)  # Already saved
    print(f"Processed data shape: {df_features.shape}")
    
    # 3. Prepare sequences
    print("\n[3/6] Creating sequences...")
    feature_cols = [col for col in df_features.columns if col not in ['date', 'crime_count']]
    
    X, y = create_sequences(
        df_features, 
        target_col='crime_count',
        feature_cols=feature_cols,
        sequence_length=SEQUENCE_LENGTH
    )
    
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    
    # 4. Split and normalize
    print("\n[4/6] Splitting and normalizing data...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, shuffle=False
    )
    
    # Normalize
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val_scaled = scaler_X.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    X_test_scaled = scaler_X.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
    
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    
    # Save scalers
    with open('results/models/scaler_X.pkl', 'wb') as f:
        pickle.dump(scaler_X, f)
    with open('results/models/scaler_y.pkl', 'wb') as f:
        pickle.dump(scaler_y, f)
    
    # 5. Build and train model
    print("\n[5/6] Building and training LSTM model...")
    model = build_lstm_model(
        sequence_length=SEQUENCE_LENGTH,
        n_features=X_train.shape[2],
        lstm_units=LSTM_UNITS
    )
    
    model.summary()
    
    history = train_model(
        model,
        X_train_scaled, y_train_scaled,
        X_val_scaled, y_val_scaled,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Save model (use .h5 format for compatibility)
    model.save('results/models/lstm_crime_model.h5')
    
    # 6. Evaluate
    print("\n[6/6] Evaluating model...")
    test_loss, test_mae = model.evaluate(X_test_scaled, y_test_scaled)
    
    # Predictions
    y_pred_scaled = model.predict(X_test_scaled).flatten()
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_test_actual = scaler_y.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
    
    # Calculate metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    mae = mean_absolute_error(y_test_actual, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
    
    # Naive baseline (predict previous day's value)
    naive_pred = y_test_actual[:-1]
    naive_actual = y_test_actual[1:]
    naive_mae = mean_absolute_error(naive_actual, naive_pred)
    
    print("\n" + "="*50)
    print("FINAL RESULTS")
    print("="*50)
    print(f"Test MAE: {mae:.2f}")
    print(f"Test RMSE: {rmse:.2f}")
    print(f"Naive Baseline MAE: {naive_mae:.2f}")
    print(f"Improvement over baseline: {((naive_mae - mae) / naive_mae * 100):.1f}%")
    
    # Save results
    results = {
        'test_mae': mae,
        'test_rmse': rmse,
        'naive_mae': naive_mae,
        'improvement_pct': (naive_mae - mae) / naive_mae * 100
    }
    pd.DataFrame([results]).to_csv('results/metrics/evaluation_results.csv', index=False)
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.title('Training History')
    
    plt.subplot(1, 2, 2)
    plt.plot(y_test_actual[:100], label='Actual', alpha=0.7)
    plt.plot(y_pred[:100], label='Predicted', alpha=0.7)
    plt.xlabel('Day')
    plt.ylabel('Crime Count')
    plt.legend()
    plt.title('Predictions vs Actual (First 100 days)')
    
    plt.tight_layout()
    plt.savefig('results/figures/model_performance.png', dpi=300, bbox_inches='tight')
    
    print("\nTraining complete! Check results/ folder for outputs.")

if __name__ == "__main__":
    main()