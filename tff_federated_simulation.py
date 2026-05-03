import os
import numpy as np
import tensorflow as tf
import tensorflow_federated as tff
from sklearn.model_selection import GroupShuffleSplit
from tf_MS_MDDNet import create_keras_ms_mddnet, TFEnsembleClassifier
from tf_centralized_model import prepare_training_chunks
from pipeline import load_preprocessed_data

def create_tff_client_datasets(X, y, groups, num_clients, batch_size=32):
    """
    Distributes subjects to N clients and creates TFF-compatible tf.data.Datasets.
    """
    unique_groups = np.unique(groups)
    np.random.seed(42)
    np.random.shuffle(unique_groups)
    client_groups = np.array_split(unique_groups, num_clients)
    
    client_datasets = []
    for cg in client_groups:
        idx = np.isin(groups, cg)
        cX_raw, cy_raw = X[idx], y[idx]
        
        if len(cy_raw) == 0:
            continue
            
        # Slice into 2s chunks for local training
        cX, cy = prepare_training_chunks(cX_raw, cy_raw)
        
        # Build tf.data pipeline
        dataset = tf.data.Dataset.from_tensor_slices((cX, cy))
        dataset = dataset.shuffle(1024).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        client_datasets.append(dataset)
        
    return client_datasets

def model_fn():
    """
    Factory function required by TFF to instantiate the model for clients and server.
    """
    keras_model = create_keras_ms_mddnet()
    return tff.learning.models.from_keras_model(
        keras_model,
        input_spec=(
            tf.TensorSpec(shape=(None, 1, 32, 500), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.int64)
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy()]
    )

def run_tff_simulation(data_path, num_clients=5, comm_rounds=15):
    print("Loading data for TFF Simulation...")
    X, y, groups = load_preprocessed_data(data_path)
    
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    
    X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test_raw, y_test = X[test_idx], y[test_idx]
    
    # 1. Create Federated Datasets
    print(f"Partitioning data into {num_clients} siloed clients...")
    federated_train_data = create_tff_client_datasets(X_train, y_train, groups_train, num_clients)
    
    # 2. Build TFF Iterative Process (FedAvg)
    fed_avg_process = tff.learning.algorithms.build_unweighted_fed_avg(
        model_fn,
        client_optimizer_fn=lambda: tf.keras.optimizers.Adam(learning_rate=0.001),
        server_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=1.0)
    )
    
    state = fed_avg_process.initialize()
    
    # Optional: Load Base Centralized Model to Jumpstart TFF
    base_model_path = "saved_models/tf_centralized_model.weights.h5"
    if os.path.exists(base_model_path):
        print(f"Injecting centralized baseline weights from {base_model_path} into Server State...")
        temp_model = create_keras_ms_mddnet()
        temp_model.load_weights(base_model_path)
        # Apply Keras weights to the TFF state
        state = fed_avg_process.set_model_weights(state, tff.learning.models.ModelWeights.from_model(temp_model))
    
    print("\n--- Starting TFF Communication Rounds ---")
    for round_num in range(1, comm_rounds + 1):
        # Distribute model to clients, train, and aggregate back
        result = fed_avg_process.next(state, federated_train_data)
        state = result.state
        metrics = result.metrics
        
        loss = metrics['client_work']['train']['loss']
        acc = metrics['client_work']['train']['sparse_categorical_accuracy']
        print(f"Round {round_num:02d} | Aggregated Train Loss: {loss:.4f} | Train Acc: {acc*100:.2f}%")

    # 3. Final Evaluation
    print("\n--- Extracting Global Model and Evaluating ---")
    global_weights = fed_avg_process.get_model_weights(state)
    
    eval_model = create_keras_ms_mddnet()
    global_weights.assign_weights_to(eval_model)
    
    ensemble = TFEnsembleClassifier(eval_model)
    correct = 0
    for i in range(len(X_test_raw)):
        trial = X_test_raw[i:i+1]
        true_lbl = y_test[i]
        pred_lbl, _ = ensemble.predict(trial)
        if pred_lbl == true_lbl:
            correct += 1
            
    print(f"========================================")
    print(f"TFF Global Model Final Accuracy: {correct/len(X_test_raw) * 100:.2f}%")
    print(f"========================================")

if __name__ == "__main__":
    run_tff_simulation("./processed_data")