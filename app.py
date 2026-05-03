import streamlit as st
import os
import torch
import random
from MS_MDDNet import MS_MDDNet, EnsembleClassifier
from pipeline import load_preprocessed_data

# ==========================================
# 1. App Configuration & UI Header
# ==========================================
st.set_page_config(page_title="MDD Detection", page_icon="🧠", layout="centered")
st.title("🧠 MDD Detection Inference")
st.markdown("Select a trained MS-MDDNet model and run an inference on a random EEG trial.")

# ==========================================
# 2. Cached Data Loading
# ==========================================
# @st.cache_data prevents the app from reloading the heavy dataset every time you click a button
@st.cache_data
def load_dataset(data_path):
    try:
        return load_preprocessed_data(data_path)
    except Exception as e:
        st.error(f"Failed to load dataset: {e}")
        return None, None, None

data_dir = "./processed_data"
X, y, groups = load_dataset(data_dir)

if X is None or len(X) == 0:
    st.warning("No data found. Please run the preprocessing pipeline first.")
    st.stop()

# ==========================================
# 3. Model Selection UI
# ==========================================
model_dir = "saved_models"
if not os.path.exists(model_dir):
    st.error(f"Directory '{model_dir}' does not exist.")
    st.stop()

# Scan for .pth files
available_models = [f for f in os.listdir(model_dir) if f.endswith(".pth")]

if not available_models:
    st.warning(f"No PyTorch models (.pth) found in '{model_dir}/'.")
    st.stop()

# Dropdown menu
selected_model_file = st.selectbox("⚙️ Choose a Trained Model:", available_models)

# ==========================================
# 4. Inference Execution
# ==========================================
st.divider()

if st.button("🚀 Run Random Inference", type="primary", use_container_width=True):
    with st.spinner('Loading model and running inference...'):
        
        # Setup Device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load Model
        model_path = os.path.join(model_dir, selected_model_file)
        model = MS_MDDNet(num_classes=2)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()

        # Pick a random trial
        idx = random.randint(0, len(X) - 1)
        trial = X[idx]
        actual_label = y[idx]
        subject_id = groups[idx]

        # Prepare Tensor
        trial_tensor = torch.tensor(trial, dtype=torch.float32).unsqueeze(0).to(device)

        # Run Ensemble Prediction
        ensemble = EnsembleClassifier(model, chunk_size=500)
        predicted_label, chunk_predictions = ensemble.predict(trial_tensor)

        # ==========================================
        # 5. Display Results
        # ==========================================
        st.subheader("Inference Results")
        st.write(f"**Subject ID:** `{subject_id}`")
        st.write(f"**Sub-trial Votes (0=HC, 1=MDD):** `{chunk_predictions}`")
        
        label_map = {0: "Healthy Control (HC)", 1: "Major Depressive Disorder"}
        
        # Display large metrics side-by-side
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Predicted Label", label_map[predicted_label])
        with col2:
            st.metric("Actual Label", label_map[actual_label])

        # Success/Error Banner
        if predicted_label == actual_label:
            st.success("✅ The model prediction is **CORRECT**!")
        else:
            st.error("❌ The model prediction is **INCORRECT**.")