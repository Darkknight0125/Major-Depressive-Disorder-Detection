import os
import torch
from torch.utils.data import DataLoader
from MS_MDDNet import MS_MDDNet
from sklearn.model_selection import GroupShuffleSplit
from pipeline import save_model, evaluate_ensemble, EEGDataset, load_preprocessed_data

def train_centralized(model, train_loader, device, epochs=50):
    """
    Standard training loop without differential privacy.
    """
    model.train()
    model.to(device)
    
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Central Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(train_loader):.4f}")
        
    return model

def run_centralized_baseline(data_path, device_name='cuda'):
    device = torch.device(device_name if torch.cuda.is_available() else 'cpu')
    print("Loading processed dataset for Centralized Baseline...")
    X, y, groups = load_preprocessed_data(data_path)
    
    # Isolate 20% of subjects for testing
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    
    train_dataset = EEGDataset(X_train, y_train, is_train=True)
    test_dataset = EEGDataset(X_test, y_test, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    model = MS_MDDNet(num_classes=2)
    
    print("\n--- Starting Centralized Training (No Privacy) ---")
    model = train_centralized(model, train_loader, device, epochs=50)
    
    acc = evaluate_ensemble(model, test_loader, device)
    print("\n========================================")
    print(f"Centralized Baseline Accuracy: {acc * 100:.2f}%")
    print("========================================")
    
    os.makedirs("saved_models", exist_ok=True)
    save_model(model, "saved_models/centralized_model.pth")

run_centralized_baseline("./processed_data")