from src.preprocessing.pipeline import run_pipeline

DATA_DIR = "./EEG_128channels_resting_lanzhou_2015/EEG_128channels_resting_lanzhou_2015"
LABEL_CSV = "./EEG_128channels_resting_lanzhou_2015/EEG_128channels_resting_lanzhou_2015/subjects_information_EEG_128channels_resting_lanzhou_2015.xlsx"
SAVE_DIR = "processed_data"

if __name__ == "__main__":
    run_pipeline(DATA_DIR, LABEL_CSV, SAVE_DIR)