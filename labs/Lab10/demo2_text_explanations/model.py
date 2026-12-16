"""Load and use a trained banking intent classifier.

This module follows the classification approach from Lab 02.

The fitted pipeline contains both the TF-IDF vectorizer
and the Logistic Regression classifier.

The prediction function provides the information needed
by the application: a predicted intent, its confidence,
and the probabilities of all possible intents.
"""

import joblib
import pandas as pd


def load_model(path):
    """Load the fitted TF-IDF and Logistic Regression pipeline."""

    model = joblib.load(path)

    return model


def predict(model, text):
    """Classify a customer request.

    Returns the predicted intent, its confidence score,
    and a DataFrame containing all class probabilities,
    ranked from highest to lowest.
    """

    # --------------------------------------------------
    # 1. Generate the model prediction
    # --------------------------------------------------

    # The fitted pipeline transforms the text using TF-IDF
    # and passes the resulting features to the classifier.

    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]


    # --------------------------------------------------
    # 2. Obtain the confidence score
    # --------------------------------------------------

    # The highest predicted class probability is used
    # as the model's confidence score.

    confidence = probabilities.max()


    # --------------------------------------------------
    # 3. Organize the class probabilities
    # --------------------------------------------------

    # The probabilities follow the same order as model.classes_.
    # Associate each intent with its corresponding probability.

    class_scores = pd.DataFrame({
        "intent": model.classes_,
        "probability": probabilities
    })

    # Rank the intents from highest to lowest probability.

    class_scores = class_scores.sort_values(
        "probability",
        ascending=False
    )


    return prediction, confidence, class_scores