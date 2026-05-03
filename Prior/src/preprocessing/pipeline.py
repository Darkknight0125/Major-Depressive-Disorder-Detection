import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from .loader import load_mat_file, extract_subject_id
from .preprocess import (
    create_mne_raw,
    bandpass_filter,
    notch_filter,
    normalize,
    segment_signal
)


def load_labels(csv_path):
    df = pd.read_excel(csv_path)

    # Adjust based on your CSV format
    label_map = {}
    for _, row in df.iterrows():
        subject_id = str(row['subject id'])
        label = int(1 if row['type'] == 'MDD' else 0)  # 0/1
        label_map[subject_id] = label

    print(label_map)
    return label_map


def process_single_file(file_path, label_map, save_dir):
    file_name = os.path.basename(file_path)
    subject_id = extract_subject_id(file_name)

    if subject_id not in label_map:
        print(f"Skipping {subject_id}, label not found")
        return

    label = label_map[subject_id]

    # Load
    data, sfreq = load_mat_file(file_path)

    # MNE Raw
    raw = create_mne_raw(data, sfreq)

    # Filtering
    raw = bandpass_filter(raw)
    raw = notch_filter(raw)

    # Get processed data
    processed = raw.get_data()

    # Normalize
    processed = normalize(processed)

    # Segment
    segments = segment_signal(processed, sfreq)

    # Save
    save_path = os.path.join(save_dir, f"{subject_id}.npz")

    np.savez_compressed(
        save_path,
        X=segments,
        y=label,
        subject_id=subject_id
    )


def run_pipeline(data_dir, label_csv, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    label_map = load_labels(label_csv)

    files = [f for f in os.listdir(data_dir) if f.endswith('.mat')]

    for file in tqdm(files):
        file_path = os.path.join(data_dir, file)
        process_single_file(file_path, label_map, save_dir)