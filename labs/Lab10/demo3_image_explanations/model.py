"""Load and use a pretrained ResNet50 image classifier.

This module follows the image classification approach from Lab 09.

It separates three responsibilities:
- Loading the pretrained model.
- Preparing an image for prediction and explanation.
- Obtaining class probabilities for a batch of images.

The prediction function can be used both by the application
and by LIME when evaluating perturbed images.
"""

import numpy as np
import torch

from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights


def load_model():
    """Load ResNet50 with pretrained ImageNet weights.

    Returns the model, its associated weight metadata,
    and the device used for inference.
    """

    # Load a model already trained on ImageNet.
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)

    # Use the GPU when available; otherwise use the CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)

    # Configure the model for inference rather than training.
    model.eval()

    return model, weights, device


def prepare_image(image):
    """Resize and crop an image for prediction and explanation.

    Returns an RGB NumPy array that can be displayed by Streamlit
    and manipulated by LIME.
    """

    # --------------------------------------------------
    # 1. Define the spatial transformations
    # --------------------------------------------------

    # Resize the image and extract a central 224 × 224 region,
    # following the preprocessing expected by the pretrained model.

    spatial_transform = transforms.Compose([
        transforms.Resize(232),
        transforms.CenterCrop(224)
    ])


    # --------------------------------------------------
    # 2. Prepare the image
    # --------------------------------------------------

    image = image.convert("RGB")
    image = spatial_transform(image)

    # Keep the image as a NumPy array with ordinary RGB pixel
    # values so that LIME can manipulate its image regions.

    image_array = np.array(image)

    return image_array


def predict(images, model, weights, device):
    """Return class probabilities for a batch of RGB images.

    The input images have already been resized and cropped.
    This function prepares them for ResNet50 and performs inference.

    Both the original image and the perturbed images generated
    by LIME pass through this function.
    """

    # --------------------------------------------------
    # 1. Convert images into PyTorch tensors
    # --------------------------------------------------

    images = np.asarray(images)

    inputs = torch.tensor(images, dtype=torch.float32)

    # NumPy images use the following dimension order:
    # (batch, height, width, channels).
    #
    # PyTorch image classifiers expect:
    # (batch, channels, height, width).

    inputs = inputs.permute(0, 3, 1, 2)


    # --------------------------------------------------
    # 2. Normalize the pixel values
    # --------------------------------------------------

    # Convert pixel values from [0, 255] to [0, 1].
    inputs = inputs / 255.0

    # Apply the same normalization used during model training.
    # The pretrained weights provide the expected mean and
    # standard deviation for each color channel.

    preprocessing = weights.transforms()

    normalize = transforms.Normalize(
        preprocessing.mean,
        preprocessing.std
    )

    inputs = normalize(inputs)

    # Move the input tensors to the same device as the model.
    inputs = inputs.to(device)


    # --------------------------------------------------
    # 3. Generate model predictions
    # --------------------------------------------------

    # We are using the trained model, not updating it.
    # Disabling gradient calculations reduces inference overhead.

    with torch.inference_mode():

        logits = model(inputs)

        # Convert the model's raw class scores into probabilities.
        probabilities = torch.softmax(logits, dim=1)


    # --------------------------------------------------
    # 4. Return the class probabilities
    # --------------------------------------------------

    # Move the results back to the CPU and convert them into
    # NumPy arrays for use by the application and LIME.

    probabilities = probabilities.cpu().numpy()

    return probabilities