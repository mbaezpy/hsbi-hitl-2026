"""Generate a local explanation for an image classification.

LIME approximates the model's behavior around an individual image
by modifying image regions and observing the resulting predictions.

This implementation follows the approach introduced in Lab 09.
"""

import numpy as np
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import slic, mark_boundaries


def explain(image, target_class, predict_batch):
    """Generate a visualization of regions supporting a selected class.

    Parameters
    ----------
    image:
        RGB image used by the model.

    target_class:
        Index of the class whose prediction we want to explain.

    predict_batch:
        Function that receives a batch of images and returns
        their predicted class probabilities.

    Returns
    -------
    An RGB image highlighting regions with positive local contributions.
    """

    # --------------------------------------------------
    # 1. Divide the image into superpixels
    # --------------------------------------------------

    # Instead of modifying individual pixels, LIME works with
    # groups of neighboring pixels called superpixels.

    segments = slic(
        image,
        n_segments=50,
        compactness=10,
        sigma=1,
        start_label=0
    )


    # --------------------------------------------------
    # 2. Generate a local explanation
    # --------------------------------------------------

    explainer = LimeImageExplainer(random_state=42)

    # LIME generates perturbed images by hiding different
    # combinations of superpixels.
    #
    # It obtains predictions for these images using predict_batch
    # and fits a simple local model to approximate the behavior
    # of the original classifier.

    explanation = explainer.explain_instance(
        image,
        classifier_fn=predict_batch,
        labels=[target_class],
        top_labels=None,
        segmentation_fn=lambda img: segments,
        hide_color=128,
        num_samples=1000,
        num_features=10,
        batch_size=32
    )


    # --------------------------------------------------
    # 3. Select relevant image regions
    # --------------------------------------------------

    # Select up to five regions with positive contributions
    # to the local explanation of the target class.
    #
    # hide_rest=True hides the remaining image regions.

    visible_image, mask = explanation.get_image_and_mask(
        target_class,
        positive_only=True,
        num_features=5,
        hide_rest=True
    )


    # --------------------------------------------------
    # 4. Generate the explanation visualization
    # --------------------------------------------------

    # The mask identifies the selected image regions.
    # Draw their boundaries to make them easier to distinguish.

    highlighted_image = mark_boundaries(
        visible_image.astype(np.uint8),
        mask
    )

    return highlighted_image