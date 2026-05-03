import os
import torch
import random
import numpy as np
from MS_MDDNet import MS_MDDNet, EnsembleClassifier
from pipeline import load_preprocessed_data

def run_inference(model_path, data_path, device_name='cuda'):
    # 1. Setup hardware device
    device = torch.device(device_name if torch.cuda.is_available() else 'cpu')

    # 2. Load the trained model
    if not os.path.exists(model_path):
        print(f"Error: Could not find model at '{model_path}'. Please check the path.")
        return
        
    print(f"Loading model weights from '{model_path}'...")
    model = MS_MDDNet(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    # Crucial: set to eval mode to freeze batch/group norm layers
    model.eval() 

    # 3. Load the preprocessed dataset
    print(f"Loading dataset from '{data_path}'...")
    X, y, groups = load_preprocessed_data(data_path)

    if len(X) == 0:
        print("Error: The dataset is empty.")
        return

    # 4. Pick a random trial
    idx = random.randint(0, len(X) - 1)
    random_trial = X[idx]
    actual_label = y[idx]
    subject_id = groups[idx]

    print(f"\n--- Selected Random Trial ---")
    print(f"Subject ID:  {subject_id}")
    print(f"Trial Index: {idx}")

    # 5. Format the data for the model
    # random_trial is currently shape (1, 32, 2500)
    # PyTorch expects a batch dimension: (Batch, Channels, Spatial, Temporal)
    # So we use unsqueeze(0) to make it (1, 1, 32, 2500)
    trial_tensor = torch.tensor(random_trial, dtype=torch.float32).unsqueeze(0).to(device)

    # 6. Run the Ensemble Prediction Strategy
    print("\n--- Running Inference ---")
    # 500 samples = 2 seconds at 250Hz
    ensemble = EnsembleClassifier(model, chunk_size=500) 
    
    # predict() handles the 10s -> 2s chunking and majority voting automatically
    predicted_label, chunk_predictions = ensemble.predict(trial_tensor)

    # 7. Display Results
    # 0 maps to Healthy Control (HC), 1 maps to Major Depressive Disorder (MDD)
    label_map = {0: "Healthy Control (HC)", 1: "Major Depressive Disorder (MDD)"}

    print(f"Sub-trial Votes (0=HC, 1=MDD): {chunk_predictions}")
    print(f"Predicted Label: {predicted_label} -> {label_map[predicted_label]}")
    print(f"Actual Label:    {actual_label} -> {label_map[actual_label]}")

    if predicted_label == actual_label:
        print("\nThe model prediction is CORRECT!")
    else:
        print("\nThe model prediction is INCORRECT.")

if __name__ == "__main__":
    # You can change this to "saved_models/centralized_model.pth" depending on which 
    # model you want to test.
    MODEL_TO_TEST = "saved_models/federated_global_model.pth" 
    DATA_DIRECTORY = "./processed_data"
    
    run_inference(MODEL_TO_TEST, DATA_DIRECTORY)