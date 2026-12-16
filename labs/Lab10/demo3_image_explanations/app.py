"""Present an image prediction and its local explanation.

The model generates predictions and scores.
The explainer uses LIME to identify relevant image regions.
The application selects and presents information to the user.

Unlike the text explanations in Demo 2, LIME explanations
are generated on demand because they require many model predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from model import load_model, prepare_image, predict
from explainer import explain


# Streamlit reruns the script when the user interacts with it.
# Cache the pretrained model so that we do not load it on every rerun.

@st.cache_resource
def get_model():
    """Load the pretrained model and reuse it across reruns."""

    return load_model()


# --------------------------------------------------
# 1. Configure the application and load the model
# --------------------------------------------------

st.set_page_config(
    page_title="Explainable Image Classifier",
    layout="wide"
)

st.title("Explainable Image Classifier")

model, weights, device = get_model()


# --------------------------------------------------
# 2. Obtain and prepare the input image
# --------------------------------------------------

# Use a provided example when the user has not uploaded an image.

example_path = Path(__file__).resolve().parents[1] / "examples/images/cat_dog.jpeg"

upload = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg"]
)

if upload is not None:
    image_file = upload
else:
    image_file = example_path

# Load the original image and prepare it for ResNet50.
original = Image.open(image_file).convert("RGB")
image = prepare_image(original)


# --------------------------------------------------
# 3. Generate model information
# --------------------------------------------------

# The prediction function accepts a batch of images.
# Here, we provide a batch containing only one image.

probabilities = predict([image], model, weights, device)[0]

# Identify the class with the highest predicted probability.
target_class = int(np.argmax(probabilities))

class_names = weights.meta["categories"]

label = class_names[target_class]
confidence = probabilities[target_class]

# Associate each ImageNet class with its predicted probability.
class_scores = pd.DataFrame({
    "class": class_names,
    "probability": probabilities
})

# Rank the classes from highest to lowest probability.
class_scores = class_scores.sort_values(
    "probability",
    ascending=False
)


# --------------------------------------------------
# 4. Organize the interface
# --------------------------------------------------

prediction_column, explanation_column = st.columns([1, 1.5])


# --------------------------------------------------
# 5. Present the model prediction
# --------------------------------------------------

with prediction_column:

    st.subheader("Model prediction")

    st.markdown("**Predicted class**")
    st.markdown(f"### {label.capitalize()}")

    st.metric("Model confidence", f"{confidence:.1%}")

    st.caption(
        "Confidence is a model score, not a guarantee of correctness."
    )


    # ----------------------------------------------
    # Present alternative predictions
    # ----------------------------------------------

    st.markdown("**Alternative predictions**")

    # Exclude the predicted class.
    alternatives = class_scores.drop(index=target_class)

    # Select the three highest-scoring alternatives.
    alternatives = alternatives.head(3).copy()

    # Convert probabilities into percentages for presentation.
    alternatives["percentage"] = alternatives["probability"] * 100

    # Select the columns to display.
    display_scores = alternatives[["class", "percentage"]]

    st.dataframe(
        display_scores,
        column_config={
            "class": "Class",
            "percentage": st.column_config.ProgressColumn(
                "Model score",
                format="%.1f%%",
                min_value=0,
                max_value=100
            )
        },
        hide_index=True
    )


    # ----------------------------------------------
    # Present the original input
    # ----------------------------------------------

    st.markdown("**Original image**")

    st.image(
        original,
        caption="Original input before resizing and cropping.",
        width=280
    )


# --------------------------------------------------
# 6. Generate and present the local explanation
# --------------------------------------------------

with explanation_column:

    st.subheader("Why this prediction?")

    st.write(
        "LIME identifies image regions that contribute positively "
        "to the model's prediction."
    )

    # Both the prediction and explanation use the same
    # resized and cropped image.

    input_column, highlighted_column = st.columns(2)

    with input_column:

        st.image(
            image,
            caption="Image used by the model"
        )


    # ----------------------------------------------
    # Generate the explanation on demand
    # ----------------------------------------------

    # Unlike the text contributions in Demo 2, LIME requires
    # predictions for many perturbed versions of the input.
    # We therefore generate an explanation only when requested.

    if st.button("Generate LIME explanation"):

        # LIME needs a function that receives a batch of images
        # and returns their class probabilities.
        #
        # This callback gives LIME access to the model's predictions
        # without requiring knowledge of its internal architecture.

        def predict_batch(images):
            return predict(images, model, weights, device)


        with st.spinner("Generating LIME explanation..."):

            highlighted = explain(
                image,
                target_class,
                predict_batch
            )


        # Present the explanation alongside the model input.

        with highlighted_column:

            st.image(
                highlighted,
                caption="Regions supporting the predicted class"
            )

    else:

        with highlighted_column:

            st.info(
                "Generate an explanation to inspect the image "
                "regions supporting the predicted class."
            )


    st.caption(
        "LIME approximates the model's behavior locally. "
        "Highlighted regions do not prove that the prediction is correct."
    )