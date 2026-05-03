import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from tf_MS_MDDNet import create_keras_ms_mddnet, TFEnsembleClassifier

# Assuming load_preprocessed_data reads the raw numpy arrays
from pipeline import load_preprocessed_data

def prepare_training_chunks(X, y, chunk_size=500):
    """
    Slices the 10-second trials (2500 samples) into 2-second sub-trials (500 samples)
    to expand the training data, mimicking your PyTorch EEGDataset.
    """
    N, C, H, W = X.shape
    num_chunks = W // chunk_size
    
    X_sub = np.zeros((N * num_chunks, C, H, chunk_size), dtype=np.float32)
    y_sub = np.zeros(N * num_chunks, dtype=np.int64)
    
    idx = 0
    for i in range(N):
        for j in range(num_chunks):
            start = j * chunk_size
            end = start + chunk_size
            X_sub[idx] = X[i, :, :, start:end]
            y_sub[idx] = y[i]
            idx += 1
            
    return X_sub, y_sub

def run_tf_centralized(data_path):
    print("Loading preprocessed data...")
    X, y, groups = load_preprocessed_data(data_path)
    
    # 80/20 Group Split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    
    X_train_raw, y_train = X[train_idx], y[train_idx]
    X_test_raw, y_test = X[test_idx], y[test_idx]
    
    # Slice training data into 2s chunks
    X_train, y_train = prepare_training_chunks(X_train_raw, y_train)
    
    model = create_keras_ms_mddnet()
    
    # Compile model with Kingma & Ba Adam parameters
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-8)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    
    # Callbacks to push for maximum accuracy
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
    ]
    
    print("\n--- Training Centralized TF Model ---")
    model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=50,
        validation_split=0.1, # Hold out 10% of train chunks for early stopping
        callbacks=callbacks,
        verbose=1
    )
    
    os.makedirs("saved_models", exist_ok=True)
    model.save_weights("saved_models/tf_centralized_model.weights.h5")
    
    # Evaluate using the Ensemble approach on the full 10s test trials
    print("\n--- Evaluating via Ensemble Voting ---")
    ensemble = TFEnsembleClassifier(model)
    correct = 0
    
    for i in range(len(X_test_raw)):
        trial = X_test_raw[i:i+1] # Keep batch dim: (1, 1, 32, 2500)
        true_lbl = y_test[i]
        pred_lbl, _ = ensemble.predict(trial)
        if pred_lbl == true_lbl:
            correct += 1
            
    print(f"========================================")
    print(f"Centralized Baseline Accuracy: {correct/len(X_test_raw) * 100:.2f}%")
    print(f"========================================")

if __name__ == "__main__":
    run_tf_centralized("./processed_data")