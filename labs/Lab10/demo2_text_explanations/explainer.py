"""Generate local explanations for the banking intent classifier.

This module follows the interpretation of linear models
introduced in Lab 09.

It calculates how individual features contribute to the
model's score for a selected intent.

The application decides which contributions to display
and how to present them to the user.
"""

import pandas as pd


def explain(model, text, label):
    """Calculate local feature contributions for a selected intent.

    Parameters
    ----------
    model:
        Fitted multiclass TF-IDF and Logistic Regression pipeline.

    text:
        Customer request to explain.

    label:
        Intent whose class score we want to explain.

    Returns
    -------
    A DataFrame containing the active features and their
    contributions to the selected class score.
    """

    # --------------------------------------------------
    # 1. Access the fitted model components
    # --------------------------------------------------

    # The pipeline contains both the feature representation
    # and the trained classifier.

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]


    # --------------------------------------------------
    # 2. Obtain the feature representation
    # --------------------------------------------------

    # Transform the text using the same fitted TF-IDF
    # representation used during prediction.

    feature_values = vectorizer.transform([text]).toarray()[0]

    # Obtain the words and phrases associated with the features.
    feature_names = vectorizer.get_feature_names_out()


    # --------------------------------------------------
    # 3. Calculate local feature contributions
    # --------------------------------------------------

    # Each class in our multiclass classifier has its own
    # set of feature coefficients.

    class_index = list(classifier.classes_).index(label)

    coefficients = classifier.coef_[class_index]

    # A feature's contribution depends on both its value
    # in the current text and its coefficient for this class.

    contributions = feature_values * coefficients


    # --------------------------------------------------
    # 4. Return the active feature contributions
    # --------------------------------------------------

    # Features absent from the current text have a TF-IDF
    # value of zero and therefore contribute nothing.

    active_features = feature_values != 0

    active_feature_names = feature_names[active_features]

    active_contributions = contributions[active_features]

    # Return the explanation as structured numerical information.
    # The application decides which features to select and display.

    explanation = pd.DataFrame({
        "feature": active_feature_names,
        "contribution": active_contributions
    })

    return explanation