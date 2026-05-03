import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from tqdm import tqdm

DATA_DIR = "processed_data"


def load_all_data():
    X_all = []
    y_all = []

    for file in os.listdir(DATA_DIR):
        if file.endswith(".npz"):
            data = np.load(os.path.join(DATA_DIR, file))
            X_all.append(data["X"])
            y_all.append(data["y"])

    return X_all, y_all


def plot_sample_signal(X_all):
    sample = X_all[0][0]  # first subject, first window

    plt.figure(figsize=(12, 4))
    plt.plot(sample[0])  # first channel
    plt.title("Sample EEG Signal (Channel 0)")
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plt.show()


def plot_multiple_channels(X_all):
    sample = X_all[0][0]

    plt.figure(figsize=(12, 6))
    for i in range(5):  # first 5 channels
        plt.plot(sample[i], label=f"Ch {i}")

    plt.legend()
    plt.title("Multiple EEG Channels")
    plt.show()


def plot_label_distribution(y_all):
    y_all = np.array(y_all)

    unique, counts = np.unique(y_all, return_counts=True)

    plt.bar(unique, counts)
    plt.xticks([0, 1], ["Healthy", "MDD"])
    plt.title("Label Distribution")
    plt.show()

    print("Label Distribution:", dict(zip(unique, counts)))


def plot_window_distribution(X_all):
    window_counts = [x.shape[0] for x in X_all]

    plt.hist(window_counts, bins=10)
    plt.title("Windows per Subject")
    plt.xlabel("Number of windows")
    plt.ylabel("Subjects")
    plt.show()

    print("Avg windows per subject:", np.mean(window_counts))


def plot_psd(X_all):
    sample = X_all[0][0][0]  # first subject, window, channel

    freqs, psd = welch(sample, fs=250)

    plt.semilogy(freqs, psd)
    plt.title("Power Spectral Density (PSD)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power")
    plt.show()


def plot_channel_variance(X_all):
    all_data = np.concatenate(X_all, axis=0)  # all windows

    variances = np.var(all_data, axis=(0, 2))  # per channel

    plt.plot(variances)
    plt.title("Channel Variance")
    plt.xlabel("Channel")
    plt.ylabel("Variance")
    plt.show()


def sanity_checks(X_all):
    shapes = [x.shape for x in X_all]

    print("\n=== SANITY CHECKS ===")
    print("Example shape:", shapes[0])
    print("Channels:", shapes[0][1])
    print("Time steps:", shapes[0][2])

    # Check NaNs
    nan_count = sum(np.isnan(x).sum() for x in X_all)
    print("Total NaNs:", nan_count)

    # Check zero channels
    zero_channels = np.sum(np.mean(X_all[0][0], axis=1) == 0)
    print("Zero channels in sample:", zero_channels)


def main():
    X_all, y_all = load_all_data()

    print(f"Loaded {len(X_all)} subjects")

    sanity_checks(X_all)

    plot_sample_signal(X_all)
    plot_multiple_channels(X_all)
    plot_label_distribution(y_all)
    plot_window_distribution(X_all)
    plot_psd(X_all)
    plot_channel_variance(X_all)


if __name__ == "__main__":
    main()