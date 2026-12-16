"""Extend the banking classifier with local feature explanations.

The model generates predictions and scores.
The explainer calculates local feature contributions.
The application selects and presents information to the user.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from model import load_model, predict
from explainer import explain


# Streamlit reruns the script when the user interacts with it.
# Cache the trained model so that we do not load it on every rerun.
@st.cache_resource
def get_model():
    """Load the fitted pipeline and reuse it across reruns."""
    # Locate the saved model relative to this Python file.
    model_path = Path(__file__).resolve().parents[1] / "models/text_classifier.joblib"
    return load_model(model_path)


# --------------------------------------------------
# 1. Configure the application and load the model
# --------------------------------------------------

st.set_page_config(
    page_title="Explainable Intent Classifier",
    layout="wide"
)

st.title("Explainable Intent Classifier")

model = get_model()


# --------------------------------------------------
# 2. Obtain the customer request
# --------------------------------------------------

# When the user updates the input, Streamlit reruns
# the application and generates a new prediction.

text = st.text_area(
    "Customer request",
    "My card was charged twice.",
    height=90
)


# --------------------------------------------------
# 3. Generate model information
# --------------------------------------------------

# Obtain the prediction, confidence and class probabilities.
prediction, confidence, class_scores = predict(model, text)

# Calculate local feature contributions for the predicted class.
contributions = explain(model, text, prediction)


# --------------------------------------------------
# 4. Organize the interface
# --------------------------------------------------

# Streamlit columns allow us to present related information
# side by side. The explanation receives slightly more space.

prediction_column, explanation_column = st.columns([1, 1.5])


# --------------------------------------------------
# 5. Present the model prediction
# --------------------------------------------------

with prediction_column:

    st.subheader("Model prediction")

    # Convert the internal class identifier into a readable label.
    display_label = prediction.replace("_", " ").capitalize()

    st.markdown("**Suggested intent**")
    st.markdown(f"### {display_label}")

    # Use a metric component to emphasize the numerical score.
    st.metric("Model confidence", f"{confidence:.1%}")

    st.caption(
        "Confidence is a model score, not a guarantee of correctness."
    )


    # ----------------------------------------------
    # Present alternative predictions
    # ----------------------------------------------

    st.markdown("**Alternative predictions**")

    # Exclude the predicted class.
    alternatives = class_scores[class_scores["intent"] != prediction]

    # Select the three highest-scoring alternatives.
    alternatives = alternatives.head(3).copy()

    # Convert internal labels into readable labels.
    alternatives["intent"] = (
        alternatives["intent"].str.replace("_", " ").str.capitalize()
    )

    # Convert probabilities into percentages for presentation.
    alternatives["percentage"] = alternatives["probability"] * 100

    # Select the columns to display.
    display_scores = alternatives[["intent", "percentage"]]

    # Streamlit can visualize numerical values as progress bars
    # directly within a DataFrame.
    st.dataframe(
        display_scores,
        column_config={
            "intent": "Intent",
            "percentage": st.column_config.ProgressColumn(
                "Model score",
                format="%.1f%%",
                min_value=0,
                max_value=100
            )
        },
        hide_index=True
    )


# --------------------------------------------------
# 6. Present the local explanation
# --------------------------------------------------

with explanation_column:

    st.subheader("Why this prediction?")

    st.write(
        "Words and phrases that increased or decreased "
        "the model's score for the suggested intent."
    )

    # The explainer returns all active feature contributions.
    # The application decides which features to present.

    # Both positive and negative contributions can be important.
    contributions["absolute_contribution"] = (
        contributions["contribution"].abs()
    )

    # Rank features by the magnitude of their contributions.
    contributions = contributions.sort_values(
        "absolute_contribution",
        ascending=False
    )

    # Limit the explanation to the ten strongest contributions.
    top_features = contributions.head(10)

    # Arrange the selected features for the horizontal bar chart.
    top_features = top_features.sort_values("contribution")


    # ----------------------------------------------
    # Visualize the selected features
    # ----------------------------------------------

    if top_features.empty:

        st.write("No known features in this request.")

    else:

        # Use different colors for positive and negative contributions.
        colors = [
            "steelblue" if value >= 0 else "indianred"
            for value in top_features["contribution"]
        ]

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.barh(
            top_features["feature"],
            top_features["contribution"],
            color=colors
        )

        # Separate positive and negative contributions.
        ax.axvline(0, color="gray", linewidth=0.8)

        ax.set_xlabel("Contribution to class score")

        # Remove unnecessary chart borders.
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()

        # Display the Matplotlib figure in Streamlit.
        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Blue: increases the class score. "
            "Red: decreases the class score."
        )

    st.caption(
        "Feature contributions describe the model's class score, "
        "not directly its predicted probability. "
        "They do not prove that the prediction is correct."
    )