import os
import glob
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_aggregate_data(processed_dir):
    """Loads all .pt files and aggregates features into a Pandas DataFrame."""
    pt_files = glob.glob(os.path.join(processed_dir, "*.pt"))
    print(f"Found {len(pt_files)} processed files. Loading data...")

    all_features = []
    all_labels = []
    
    bands = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']
    
    mdd_count = 0
    hc_count = 0
    total_epochs = 0

    for filepath in pt_files:
        data = torch.load(filepath)
        features = data['features'].numpy() # Shape: (epochs, 128 channels, 5 bands)
        label = data['label']
        
        # Track subjects
        if label == 1:
            mdd_count += 1
        else:
            hc_count += 1
            
        total_epochs += features.shape[0]

        # Aggregate: Average the power across all 128 channels for a "Global" metric
        # Resulting shape: (epochs, 5 bands)
        global_features = np.mean(features, axis=1) 
        
        all_features.append(global_features)
        
        # Create a label array matching the number of epochs
        label_array = np.full((global_features.shape[0], 1), label)
        all_labels.append(label_array)

    # Concatenate everything into massive arrays
    X = np.vstack(all_features)
    y = np.vstack(all_labels).flatten()

    # Build a DataFrame for easy plotting
    df = pd.DataFrame(X, columns=bands)
    df['Diagnosis'] = np.where(y == 1, 'MDD', 'Healthy Control')
    
    print("\n--- Dataset Metrics ---")
    print(f"Total Subjects: {mdd_count + hc_count}")
    print(f"  -> MDD Subjects: {mdd_count}")
    print(f"  -> HC Subjects:  {hc_count}")
    print(f"Total Training Epochs: {total_epochs}")
    print("-----------------------\n")
    
    return df

def plot_spectral_differences(df):
    """Plots a comparative boxplot of frequency bands."""
    print("Generating visualization...")
    
    # "Melt" the dataframe so seaborn can plot it grouped by Band and Diagnosis
    df_melted = df.melt(id_vars=['Diagnosis'], var_name='Frequency Band', value_name='Global Power (PSD)')
    
    plt.figure(figsize=(12, 6))
    
    # Create a stylized boxplot
    sns.boxplot(
        data=df_melted, 
        x='Frequency Band', 
        y='Global Power (PSD)', 
        hue='Diagnosis',
        palette={'MDD': '#d62728', 'Healthy Control': '#1f77b4'},
        showfliers=False # Hide extreme outliers to make the main distribution visible
    )
    
    plt.title('Global EEG Spectral Power: MDD vs. Healthy Controls', fontsize=16)
    plt.ylabel('Power (Normalized)', fontsize=12)
    plt.xlabel('Frequency Band', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(title='Group')
    plt.tight_layout()
    
    plt.show()

if __name__ == "__main__":
    PROCESSED_DATA_DIR = "./modma__128rest_processed" 
    
    # Ensure the directory exists
    if not os.path.exists(PROCESSED_DATA_DIR):
        print(f"Error: Could not find directory '{PROCESSED_DATA_DIR}'.")
    else:
        df = load_and_aggregate_data(PROCESSED_DATA_DIR)
        plot_spectral_differences(df)