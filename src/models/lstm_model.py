import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

def build_lstm_model(sequence_length, n_features, lstm_units=64):
    """
    Build LSTM model for crime forecasting.
    
    Args:
        sequence_length: Length of input sequences
        n_features: Number of features per timestep
        lstm_units: Number of LSTM units (default: 64)
    """
    model = keras.Sequential([
        layers.Input(shape=(sequence_length, n_features)),
        
        # First LSTM layer - learns long-term patterns
        layers.LSTM(lstm_units, return_sequences=True),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Second LSTM layer - refines patterns
        layers.LSTM(lstm_units // 2, return_sequences=False),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Dense layers for final prediction
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)  # Regression output
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0005),  # Lower learning rate
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    """
    Train LSTM model with learning rate reduction.
    No early stopping - will run for all epochs.
    """
    import os
    
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=0.00001,
        verbose=1
    )
    
    # Fix for Keras version compatibility - use .h5 format
    model_checkpoint = keras.callbacks.ModelCheckpoint(
        'results/models/best_model.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=1,
        save_weights_only=False
    )
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[reduce_lr, model_checkpoint],
        verbose=1
    )
    
    return history