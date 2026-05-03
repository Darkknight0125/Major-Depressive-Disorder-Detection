import scipy.io as sio
import numpy as np
import os


def load_mat_file(file_path):
    mat = sio.loadmat(file_path)

    # Find EEG data key (dynamic)
    eeg_key = None
    for key in mat.keys():
        if key.startswith('a'):  # data key pattern
            eeg_key = key
            break

    if eeg_key is None:
        raise ValueError(f"No EEG data found in {file_path}")

    data = mat[eeg_key]  # shape: (channels, time)

    sampling_rate = int(mat['samplingRate'][0][0])

    return data.astype(np.float32), sampling_rate


def extract_subject_id(file_name):
    # Example: 02010006rest 20150528 0928.mat
    subject_id = file_name.split('rest')[0][1:]
    return subject_id.rstrip('_')