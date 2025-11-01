import streamlit as st
import numpy as np
import pickle

# --- File Name (Updated to .sav) ---
MODEL_FILE = 'breast_cancer_model.sav'

# --- Load Model ---
try:
    # Load the trained model
    model = pickle.load(open(MODEL_FILE, 'rb'))
    st.sidebar.success("Model loaded successfully!")
    
except FileNotFoundError:
    st.error(f"Error: Model file '{MODEL_FILE}' not found. Place it in the same directory as app.py.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# --- Feature Names (The 30 inputs your model needs) ---
COLUMN_NAMES = [
    "mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness",
    "mean compactness", "mean concavity", "mean concave points", "mean symmetry",
    "mean fractal dimension", "radius error", "texture error", "perimeter error",
    "area error", "smoothness error", "compactness error", "concavity error",
    "concave points error", "symmetry error", "fractal dimension error",
    "worst radius", "worst texture", "worst perimeter", "worst area", 
    "worst smoothness", "worst compactness", "worst concavity", "worst concave points",
    "worst symmetry", "worst fractal dimension"
]


# --- Streamlit Interface Setup ---
st.title("Breast Cancer Prediction App 🎀")
st.markdown("Please enter the **30 feature values** for the prediction. (0: Malignant, 1: Benign)")

user_input_data = {}

# Use a form to manage inputs and submit
with st.form("prediction_form", clear_on_submit=False):
    st.header("Patient Feature Input")
    
    cols = st.columns(3) # Use 3 columns to organize the 30 inputs
    
    for i, col_name in enumerate(COLUMN_NAMES):
        with cols[i % 3]: 
            # Use st.number_input for float values
            user_input_data[col_name] = st.number_input(
                label=f"**{col_name.title()}**", 
                value=0.0, # Default value
                step=0.0001,
                format="%f",
                key=f"input_{i}"
            )
            
    submitted = st.form_submit_button("Get Prediction")

# --- Prediction Logic ---
if submitted:
    
    # 1. Prepare input list in the correct order
    input_list = [user_input_data[col] for col in COLUMN_NAMES]
    
    # 2. Convert to numpy array and reshape (1 sample, 30 features)
    input_data_as_numpy_array = np.asarray(input_list, dtype=np.float64)
    final_input = input_data_as_numpy_array.reshape(1, -1) # Input ready for the model
    
    
    # 3. Make the prediction
    try:
        prediction = model.predict(final_input)
        
        st.subheader("--- Prediction Result ---")

        # The prediction logic from your original Colab code
        if (prediction[0] == 0):
            st.error('The Breast Cancer is **Malignant** (Cancerous) 🔴')
            st.balloons()
        else:
            st.success('The Breast Cancer is **Benign** (Non-Cancerous) 🟢')
            
        st.markdown("***Disclaimer: This is a prediction tool, not a medical diagnosis.***")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")



## Step 4: Run the App Locally ▶️

