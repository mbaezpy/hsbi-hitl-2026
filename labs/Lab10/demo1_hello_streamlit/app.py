"""Connect the saved banking classifier to a first Streamlit interface.

Streamlit reruns this file from top to bottom when a widget changes. The
cached model survives those reruns, so it does not need to be loaded each time.
"""
from pathlib import Path

import joblib
import streamlit as st

# Streamlit reruns the script when the user interacts with it.
# Cache the trained model so that we do not load it on every rerun.
@st.cache_resource
def load_model():
    """Load and cache the fitted vectorizer and classifier pipeline."""
    # Locate the saved model relative to this Python file.
    model_path = Path(__file__).resolve().parents[1] / "models/text_classifier.joblib"
    return joblib.load(model_path)


# 1. Load the model prepared in the notebook.
model = load_model()

# 2. A change to this input reruns the script and updates the prediction.
st.title("Banking intent classifier")
text = st.text_area("Customer request", "My card was charged twice.")

# 3. Generate a prediction and its associated model probability.
prediction = model.predict([text])[0]
probabilities = model.predict_proba([text])[0]
confidence = probabilities.max()

# 4. Present the model output to the user.
st.subheader("Model prediction")
st.write("Intent:", prediction.replace("_", " ").capitalize())
st.write(f"Confidence: {confidence:.1%}")
st.caption("Confidence is a model score, not a guarantee of correctness.")
