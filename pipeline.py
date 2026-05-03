import os
import glob
import numpy as np
import mne
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from opacus import PrivacyEngine
from MS_MDDNet import MS_MDDNet, EnsembleClassifier

# 1-indexed channels from the prompt converted to 0-indexed for NumPy/PyTorch
TARGET_CHANNELS_1_IDX = [28, 35, 41, 47, 52, 53, 42, 36, 29, 20, 13, 30, 37, 54, 
                         31, 7, 106, 80, 79, 87, 105, 112, 118, 111, 104, 93, 86, 
                         92, 98, 103, 110, 117]
TARGET_CHANNELS_0_IDX = [ch - 1 for ch in TARGET_CHANNELS_1_IDX]

# Paper specs
SR = 250  # Sampling Rate
TRIAL_LEN_SEC = 10
SUB_TRIAL_LEN_SEC = 2
TRIAL_SAMPLES = SR * TRIAL_LEN_SEC          # 2500 samples
SUB_TRIAL_SAMPLES = SR * SUB_TRIAL_LEN_SEC  # 500 samples

def load_modma_dataset(data_dir):
    """
    Loads .raw files, extracts 32 channels, and chunks into 10-second trials.
    Returns features (X), labels (y), and subject IDs (groups) for CS-CV.
    """
    X_list, y_list, groups_list = [], [], []
    file_paths = glob.glob(os.path.join(data_dir, "*.raw"))
    
    # Paper notes 3 subjects were excluded due to corrupted recordings.
    excluded_subjects = ['02010033', '02010023', '02020027_', '02020029_', '02030014', '02030007 20151103 2129', '02030021', '02020023_', '02020026_'] 
    
    for file_path in file_paths:
        print(f'Processing: ${file_path}')
        filename = os.path.basename(file_path)
        subject_id = filename.split('erp')[0] # e.g., "02010002"
        
        if subject_id in excluded_subjects:
            continue
            
        # Infer label from filename (Adjust based on exact MODMA naming convention)
        # Typically, 0201 indicates one class (e.g., MDD) and 0202 another (HC)
        label = 1 if '0201' in subject_id else 0 
        print(label)
        
        # Load raw EEG
        raw = mne.io.read_raw_egi(file_path, preload=True, verbose=False)
        data = raw.get_data() # Shape: (128, total_samples)
        
        # Extract the specific 32 channels
        data_32ch = data[TARGET_CHANNELS_0_IDX, :]
        
        # Chunk into 10-second trials (2500 samples)
        total_samples = data_32ch.shape[1]
        num_trials = total_samples // TRIAL_SAMPLES
        
        for i in range(num_trials):
            start = i * TRIAL_SAMPLES
            end = start + TRIAL_SAMPLES
            trial_data = data_32ch[:, start:end]
            
            X_list.append(trial_data)
            y_list.append(label)
            groups_list.append(subject_id)
            
    # Convert to arrays and add the channel dimension expected by PyTorch (B, 1, 32, Samples)
    X = np.array(X_list)
    X = np.expand_dims(X, axis=1) 
    y = np.array(y_list)
    groups = np.array(groups_list)
    
    return X, y, groups


def save_preprocessed_data(X, y, groups, save_path):
    os.makedirs(save_path, exist_ok=True)
    np.save(os.path.join(save_path, "X.npy"), X)
    np.save(os.path.join(save_path, "y.npy"), y)
    np.save(os.path.join(save_path, "groups.npy"), groups)
    print(f"Saved processed data to {save_path}")


def load_preprocessed_data(load_path):
    X = np.load(os.path.join(load_path, "X.npy"))
    y = np.load(os.path.join(load_path, "y.npy"))
    groups = np.load(os.path.join(load_path, "groups.npy"))
    print(f"Loaded processed data from {load_path}")
    return X, y, groups


def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


def load_model(model_class, path, device):
    model = model_class(num_classes=2)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model


class EEGDataset(Dataset):
    def __init__(self, X, y, is_train=True):
        """
        If is_train=True, breaks 10s trials into 2s sub-trials dynamically.
        If is_train=False, keeps the full 10s trial for ensemble testing.
        """
        self.is_train = is_train
        
        if is_train:
            # Reshape (B, 1, 32, 2500) -> (B * 5, 1, 32, 500)
            B, C, H, W = X.shape
            num_chunks = W // SUB_TRIAL_SAMPLES
            
            X_sub = np.zeros((B * num_chunks, C, H, SUB_TRIAL_SAMPLES))
            y_sub = np.zeros(B * num_chunks)
            
            idx = 0
            for i in range(B):
                for j in range(num_chunks):
                    start = j * SUB_TRIAL_SAMPLES
                    end = start + SUB_TRIAL_SAMPLES
                    X_sub[idx] = X[i, :, :, start:end]
                    y_sub[idx] = y[i]
                    idx += 1
                    
            self.X = torch.tensor(X_sub, dtype=torch.float32)
            self.y = torch.tensor(y_sub, dtype=torch.long)
        else:
            self.X = torch.tensor(X, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    

def train_with_privacy(model, train_loader, device, epochs=50, target_epsilon=50.0, target_delta=1e-5):
    """
    Local training loop with Differential Privacy enabled.
    """
    model.train()
    model.to(device)
    
    criterion = torch.nn.CrossEntropyLoss()
    # Kingma & Ba params as per paper
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
    
    privacy_engine = PrivacyEngine()
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        epochs=epochs,
        target_epsilon=target_epsilon,
        target_delta=target_delta,
        max_grad_norm=1.2,
    )
    
    for epoch in range(epochs):
        print(f'Ongoing epoch: ${epoch}')
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
    # Return standard model (stripping DP wrappers for inference)
    return model._module

def evaluate_ensemble(model, test_loader, device):
    """
    Evaluates the model using the 10s -> 2s chunk voting strategy.
    """
    ensemble = EnsembleClassifier(model, chunk_size=SUB_TRIAL_SAMPLES)
    
    correct = 0
    total = 0
    
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Test loader provides batch of 10s trials: (B, 1, 32, 2500)
        for i in range(inputs.size(0)):
            trial_tensor = inputs[i:i+1] # Keep batch dim: (1, 1, 32, 2500)
            true_label = targets[i].item()
            
            pred_label, _ = ensemble.predict(trial_tensor)
            
            if pred_label == true_label:
                correct += 1
            total += 1
            
    return correct / total

def prepare_and_save(data_dir, save_path):
    X, y, groups = load_modma_dataset(data_dir)
    save_preprocessed_data(X, y, groups, save_path)

def run_10_fold_cscv(data_path, device_name='cuda'):
    device = torch.device(device_name if torch.cuda.is_available() else 'cpu')

    print("Loading processed dataset...")
    X, y, groups = load_preprocessed_data(data_path)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("groups shape:", groups.shape)

    print("Unique labels:", np.unique(y, return_counts=True))
    print("Unique groups:", len(np.unique(groups)))

    print(y)

    sgkf = StratifiedGroupKFold(n_splits=10)
    fold_accuracies = []

    os.makedirs("saved_models", exist_ok=True)

    for fold, (train_idx, test_idx) in enumerate(sgkf.split(X, y, groups)):
        print(f"\n--- Starting Fold {fold + 1}/10 ---")

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        print("Train size:", len(train_idx), "Test size:", len(test_idx))

        train_dataset = EEGDataset(X_train, y_train, is_train=True)
        test_dataset = EEGDataset(X_test, y_test, is_train=False)
        print("Train dataset length:", len(train_dataset))

        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        model = MS_MDDNet(num_classes=2)

        model = train_with_privacy(
            model=model,
            train_loader=train_loader,
            device=device,
            epochs=50
        )

        fold_acc = evaluate_ensemble(model, test_loader, device)
        fold_accuracies.append(fold_acc)

        print(f"Fold {fold + 1} Accuracy: {fold_acc * 100:.2f}%")

        # Save model per fold
        save_model(model, f"saved_models/model_fold_{fold+1}.pth")

    print("\n========================================")
    print(f"Mean Accuracy: {np.mean(fold_accuracies) * 100:.2f}%")
    print(f"Std Dev:       {np.std(fold_accuracies) * 100:.2f}%")
    print("========================================")


if __name__ == "__main__":
    prepare_and_save(
        './EEG_128channels_ERP_lanzhou_2015/EEG_128channels_ERP_lanzhou_2015/',
        './processed_data'
    )
    # run_10_fold_cscv("./processed_data")