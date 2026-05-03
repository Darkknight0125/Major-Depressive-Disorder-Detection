import matplotlib.pyplot as plt
import glob
import os
import mne
import numpy as np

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

def plot_and_save_records_fixed(
    data_dir,
    save_dir="visualizations",
    seconds=10
):
    os.makedirs(save_dir, exist_ok=True)
    file_paths = glob.glob(os.path.join(data_dir, "*.raw"))

    for file_path in file_paths:
        filename = os.path.basename(file_path)
        save_path = os.path.join(save_dir, filename.replace(".raw", ".png"))

        print(f"Processing: {filename}")

        try:
            raw = mne.io.read_raw_egi(file_path, preload=True, verbose=False)
            data = raw.get_data()  # (128, total_samples)

            # ✅ Select your 32 channels
            data = data[TARGET_CHANNELS_0_IDX, :]

            samples = data.shape[1]  # use full recording
            data = data[:, :samples]

            # ✅ Normalize each channel (critical fix)
            data = (data - np.mean(data, axis=1, keepdims=True)) / (
                np.std(data, axis=1, keepdims=True) + 1e-8
            )

            # Plot
            plt.figure(figsize=(12, 8))

            for ch in range(data.shape[0]):
                plt.plot(data[ch] + ch * 5, linewidth=0.7)  # smaller offset

            plt.title(filename)
            plt.xlabel("Samples (250 Hz)")
            plt.ylabel("Normalized amplitude (offset)")
            plt.tight_layout()

            plt.savefig(save_path, dpi=150)
            plt.close()

            """ fig, axes = plt.subplots(8, 4, figsize=(12, 10))
            axes = axes.flatten()

            for ch in range(32):
                axes[ch].plot(data[ch], linewidth=0.6)
                axes[ch].set_title(f"Ch {ch}", fontsize=6)
                axes[ch].axis('off') """

        except Exception as e:
            print(f"❌ Error reading {filename}: {e}")

plot_and_save_records_fixed(
    "./EEG_128channels_ERP_lanzhou_2015/EEG_128channels_ERP_lanzhou_2015/",
    save_dir="./visualizations",
    seconds=10
)