import torch
import os
from torch.utils.data import DataLoader
from MS_MDDNet import MS_MDDNet
from sklearn.model_selection import GroupShuffleSplit
import numpy as np
from pipeline import load_preprocessed_data, EEGDataset, train_with_privacy, evaluate_ensemble, save_model

def create_fl_clients(X, y, groups, num_clients):
    """
    Distributes subjects (groups) evenly across N clients to simulate real-world data silos.
    """
    unique_groups = np.unique(groups)
    np.random.seed(42)
    np.random.shuffle(unique_groups)
    
    # Split subjects into N chunks
    client_groups = np.array_split(unique_groups, num_clients)
    
    client_data = []
    for cg in client_groups:
        idx = np.isin(groups, cg)
        client_data.append((X[idx], y[idx]))
        
    return client_data

def fed_avg(global_model, client_weights):
    """
    Aggregates client model weights by taking the mean.
    """
    global_dict = global_model.state_dict()
    
    for k in global_dict.keys():
        # Stack the weights for layer 'k' from all clients and take the mean
        global_dict[k] = torch.stack([client_weights[i][k].float() for i in range(len(client_weights))], 0).mean(0)
        
    global_model.load_state_dict(global_dict)
    return global_model

def run_federated_learning(data_path, num_clients=5, comm_rounds=10, local_epochs=5, device_name='cuda'):
    device = torch.device(device_name if torch.cuda.is_available() else 'cpu')
    print(f"Loading processed dataset for Federated Learning ({num_clients} Nodes)...")
    X, y, groups = load_preprocessed_data(data_path)
    
    # 80/20 Train-Test Split by Subject
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    
    X_train, y_train, groups_train = X[train_idx], y[train_idx], groups[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    # Prepare global test set
    test_dataset = EEGDataset(X_test, y_test, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Distribute training data to N clients
    client_data = create_fl_clients(X_train, y_train, groups_train, num_clients)
    
    # Initialize Global Model
    global_model = MS_MDDNet(num_classes=2).to(device)
    base_model_path = "saved_models/centralized_model.pth"
    
    if os.path.exists(base_model_path):
        print(f"Loading baseline centralized model from '{base_model_path}'...")
        # Load the weights into the global model
        global_model.load_state_dict(torch.load(base_model_path, map_location=device))
    else:
        print(f"WARNING: Baseline model '{base_model_path}' not found. Starting from scratch.")
    
    print("\n--- Starting Federated Learning with Local DP ---")
    for round in range(comm_rounds):
        print(f"\n--- Communication Round {round + 1}/{comm_rounds} ---")
        client_weights = []
        
        for client_id in range(num_clients):
            print(f"  Training Node {client_id + 1}...")
            cX, cy = client_data[client_id]
            
            # Skip if client has no data
            if len(cy) == 0:
                continue
                
            client_dataset = EEGDataset(cX, cy, is_train=True)
            client_loader = DataLoader(client_dataset, batch_size=32, shuffle=True)
            
            # Initialize a fresh local model synced with current global weights
            local_model = MS_MDDNet(num_classes=2).to(device)
            local_model.load_state_dict(global_model.state_dict())
            
            # Train locally with Differential Privacy
            local_model = train_with_privacy(
                model=local_model,
                train_loader=client_loader,
                device=device,
                epochs=local_epochs,
                target_epsilon=10.0,
                target_delta=1e-5
            )
            
            # Store trained weights for aggregation
            client_weights.append(local_model.state_dict())
            
        # Aggregate all client weights into the global model
        global_model = fed_avg(global_model, client_weights)
        
        # Evaluate aggregated model on unseen test set
        round_acc = evaluate_ensemble(global_model, test_loader, device)
        print(f"-> Round {round + 1} Global Test Accuracy: {round_acc * 100:.2f}%")

    print("\n========================================")
    print(f"Final Federated Global Accuracy: {round_acc * 100:.2f}%")
    print("========================================")
    
    save_model(global_model, "saved_models/federated_global_model.pth")

run_federated_learning("./processed_data")