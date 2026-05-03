import os
import glob
import numpy as np
import scipy.io as sio
import mne
import torch

class MODMAPreprocessor:
    def __init__(self, filepath, n_channels=128):
        self.filepath = filepath
        self.n_channels = n_channels
        self.sfreq = 250.0 # Default, will be updated from file if available
        self.raw = None
        self.epochs = None
        self.features = {}

    def load_data(self):
        """Extracts the EEG array dynamically, scales it, and converts to MNE Raw."""
        mat_data = sio.loadmat(self.filepath)
        
        # 1. Extract Sampling Rate (if present in the file)
        if 'samplingRate' in mat_data:
            self.sfreq = float(mat_data['samplingRate'][0][0])
            
        # 2. Identify the core EEG data key by filtering out metadata
        ignore_terms = ['__', 'samplingrate', 'impedance']
        valid_keys = [k for k in mat_data.keys() if not any(t in k.lower() for t in ignore_terms)]
        
        if not valid_keys:
            raise ValueError(f"No valid data found in {self.filepath}.")
            
        # Get the largest valid array (safest fallback)
        target_key = max(valid_keys, key=lambda k: getattr(mat_data[k], 'size', 0))
        eeg_array = mat_data[target_key]
        
        # 3. Shape validation (Timepoints should be > Channels)
        if len(eeg_array.shape) != 2:
            eeg_array = np.squeeze(eeg_array)
            
        if eeg_array.shape[0] > eeg_array.shape[1]:
            eeg_array = eeg_array.T 
            
        # 4. Trim extra trigger/empty channels (like the row of 0s in your dump)
        if eeg_array.shape[0] > self.n_channels:
            eeg_array = eeg_array[:self.n_channels, :]
        elif eeg_array.shape[0] < self.n_channels:
            raise ValueError(f"Found only {eeg_array.shape[0]} channels, expected {self.n_channels}.")
            
        # 5. Scale to Volts (Crucial for MNE peak-to-peak rejection)
        max_amp = np.max(np.abs(eeg_array))
        if max_amp > 1.0:
            eeg_array = eeg_array * 1e-6
            
        # --- UPDATED: EGI Channel Naming and Montage ---
        # Net Station 128-channel arrays use 'E1' through 'E128'
        ch_names = [f'E{i+1}' for i in range(self.n_channels)]
        ch_types = ['eeg'] * self.n_channels
        info = mne.create_info(ch_names=ch_names, sfreq=self.sfreq, ch_types=ch_types)
        
        mne.set_log_level('WARNING') 
        self.raw = mne.io.RawArray(eeg_array, info)
        
        # Apply the standard EGI 128-channel 3D map
        try:
            montage = mne.channels.make_standard_montage('GSN-HydroCel-128')
            self.raw.set_montage(montage)
        except Exception as e:
            print(f"    Warning: Could not apply montage. Interpolation may fail. ({e})")
        # -----------------------------------------------

    def handle_bad_channels(self):
        """Statistically detects and spatially interpolates dead/noisy channels."""
        data = self.raw.get_data()
        
        # Calculate standard deviation for each channel
        channel_stds = np.std(data, axis=1)
        median_std = np.median(channel_stds)
        
        bads = []
        for i, std in enumerate(channel_stds):
            # If standard deviation is > 4x median (massive noise) or < 0.05x (dead/flat electrode)
            if std > 4 * median_std or std < 0.05 * median_std:
                bads.append(self.raw.ch_names[i])
                
        if bads:
            print(f"    Interpolating {len(bads)} bad channels...")
            self.raw.info['bads'] = bads
            self.raw.interpolate_bads(reset_bads=True)

    def filter_and_clean(self, l_freq=0.5, h_freq=45.0):
        # 1. Fix bad channels first!
        self.handle_bad_channels()
        
        # 2. Average Reference (now safe because the huge noise spikes are gone)
        self.raw.set_eeg_reference('average', projection=False)
        
        # 3. Bandpass Filter
        self.raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin')

    def apply_ica(self, n_components=20, random_state=97):
        """Runs ICA to remove generic blink/muscle artifact components."""
        ica = mne.preprocessing.ICA(n_components=n_components, random_state=random_state, max_iter='auto')
        ica.fit(self.raw)
        
        # Automatically excluding the two highest-variance components (usually blinks/EOG)
        ica.exclude = [0, 1] 
        self.raw = ica.apply(self.raw)
        
    def create_epochs(self, duration=2.0, overlap=0.0):
        """Slices data and drops heavily corrupted windows."""
        self.epochs = mne.make_fixed_length_epochs(
            self.raw, duration=duration, overlap=overlap, preload=True
        )
        
        # --- UPDATED: Relaxed threshold for 128-channel data ---
        reject_criteria = dict(eeg=250e-6) # 250 microvolts
        # -------------------------------------------------------
        
        self.epochs.drop_bad(reject=reject_criteria)
        
        if len(self.epochs) == 0:
            raise ValueError("All epochs were dropped. The recording is entirely noise.")

    def extract_frequency_features(self):
        """Extracts Power Spectral Density across 5 standard brainwave bands."""
        bands = {
            'Delta': (0.5, 4.0), 'Theta': (4.0, 8.0),
            'Alpha': (8.0, 13.0), 'Beta':  (13.0, 30.0), 'Gamma': (30.0, 45.0)
        }
        
        spectrum = self.epochs.compute_psd(method='welch', fmin=0.5, fmax=45.0, n_fft=256)
        psds, freqs = spectrum.get_data(return_freqs=True)
        
        feature_list = []
        for epoch_idx in range(psds.shape[0]):
            epoch_features = []
            for channel_idx in range(psds.shape[1]):
                chan_psd = psds[epoch_idx, channel_idx, :]
                band_powers = [np.sum(chan_psd[np.logical_and(freqs >= fmin, freqs <= fmax)]) 
                               for _, (fmin, fmax) in bands.items()]
                epoch_features.append(band_powers)
            feature_list.append(epoch_features)
            
        # Convert directly to a PyTorch tensor for deep learning
        tensor_features = torch.tensor(np.array(feature_list), dtype=torch.float32)
        return tensor_features


def process_dataset(input_dir, output_dir):
    """Batch processes all .mat files in the input directory."""
    os.makedirs(output_dir, exist_ok=True)
    mat_files = glob.glob(os.path.join(input_dir, "*.mat"))
    
    print(f"Found {len(mat_files)} files. Starting batch processing...\n")
    
    success_count = 0
    for filepath in mat_files:
        filename = os.path.basename(filepath)
        
        # MODMA Labeling Convention: '020' = MDD, '021' = Healthy Control
        if filename.startswith('020'):
            label = 1  
        elif filename.startswith('021'):
            label = 0  
        else:
            continue
            
        print(f"Processing: {filename} (Label: {label})")
        
        try:
            # Execute Pipeline
            pipeline = MODMAPreprocessor(filepath=filepath)
            pipeline.load_data()
            pipeline.filter_and_clean()
            pipeline.apply_ica()
            pipeline.create_epochs(duration=2.0)
            features = pipeline.extract_frequency_features()
            
            # Save Output
            output_filepath = os.path.join(output_dir, filename.replace('.mat', '_processed.pt'))
            torch.save({
                'subject_id': filename.split(' ')[0],
                'features': features,
                'label': label
            }, output_filepath)
            
            print(f"  -> Success! Saved tensor shape: {features.shape}")
            success_count += 1
            
        except Exception as e:
            print(f"  -> Failed: {str(e)}")
            
    print(f"\nProcessing complete. Successfully processed {success_count}/{len(mat_files)} files.")

# ==========================================
# Execution Block
# ==========================================
if __name__ == "__main__":
    # Update these paths to point to your local directories
    RAW_DATA_DIR = "./EEG_128channels_resting_lanzhou_2015/EEG_128channels_resting_lanzhou_2015"      
    PROCESSED_DATA_DIR = "./modma__128rest_processed" 
    
    process_dataset(RAW_DATA_DIR, PROCESSED_DATA_DIR)