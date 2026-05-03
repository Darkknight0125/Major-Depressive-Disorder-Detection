import mne
import numpy as np


def create_mne_raw(data, sfreq):
    n_channels = data.shape[0]

    ch_names = [f"EEG{i}" for i in range(n_channels)]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")

    raw = mne.io.RawArray(data, info)
    return raw


def bandpass_filter(raw):
    return raw.filter(l_freq=0.5, h_freq=45.0, verbose=False)


def notch_filter(raw):
    return raw.notch_filter(freqs=50, verbose=False)


def normalize(data):
    # Z-score per channel
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True) + 1e-8
    return (data - mean) / std


def segment_signal(data, sfreq, window_sec=2, overlap=0.5):
    window_size = int(window_sec * sfreq)
    step = int(window_size * (1 - overlap))

    segments = []

    for start in range(0, data.shape[1] - window_size, step):
        segment = data[:, start:start + window_size]
        segments.append(segment)

    return np.array(segments)