import numpy as np
import glob
import os
import mne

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

def compute_weirdness_score(data):
    """
    data: shape (32, samples)
    Returns a scalar weirdness score (higher = worse)
    """
    score = 0.0

    # 1. Variance check (flat or explosive)
    std_per_ch = np.std(data, axis=1)
    mean_std = np.mean(std_per_ch)

    # Penalize too low or too high variance
    score += np.sum(std_per_ch < 1e-6) * 5      # flat channels
    score += np.sum(std_per_ch > 1e3) * 5       # extreme noise

    # 2. Amplitude range
    max_val = np.max(np.abs(data))
    if max_val > 1e4:
        score += 10

    # 3. Dead signal detection (constant segments)
    diff = np.diff(data, axis=1)
    zero_diff_ratio = np.mean(np.abs(diff) < 1e-8)
    score += zero_diff_ratio * 20

    # 4. Channel similarity (all channels identical = bad)
    corr_matrix = np.corrcoef(data)
    upper = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
    high_corr = np.mean(upper > 0.98)
    score += high_corr * 10

    # 5. NaN / Inf
    if np.isnan(data).any() or np.isinf(data).any():
        score += 50

    # 6. Global std sanity
    if mean_std < 1e-5 or mean_std > 1e3:
        score += 10

    return score


def find_weird_records(data_dir, top_k=10, max_seconds=300):
    file_paths = glob.glob(os.path.join(data_dir, "*.raw"))
    results = []

    for file_path in file_paths:
        filename = os.path.basename(file_path)
        print(f"Analyzing: {filename}")

        try:
            raw = mne.io.read_raw_egi(file_path, preload=True, verbose=False)
            data = raw.get_data()

            # Select your 32 channels
            data = data[TARGET_CHANNELS_0_IDX, :]

            # Limit duration (for speed)
            samples = min(data.shape[1], SR * max_seconds)
            data = data[:, :samples]

            score = compute_weirdness_score(data)
            print(score)
            results.append((filename, score))

        except Exception as e:
            print(f"❌ Error: {filename}")
            results.append((filename, 1000))  # force to top as worst

    # Sort by score (descending = worst first)
    results.sort(key=lambda x: x[1], reverse=True)

    print("\n===== WORST FILES =====")
    for fname, score in results[:top_k]:
        print(f"{fname} --> score: {score:.2f}")

    return results


results = find_weird_records(
    "./EEG_128channels_ERP_lanzhou_2015/EEG_128channels_ERP_lanzhou_2015/",
    top_k=30
)