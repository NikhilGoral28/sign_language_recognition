# utils/predictor.py
import numpy as np
import cv2
from utils.model_loader import load_model, load_labels

# Load once and reuse
model = load_model()
labels = load_labels()

def predict_sign(image):
    """
    Predict the ASL sign from the given image using the loaded model.

    Args:
        image (numpy.ndarray): Grayscale image of the hand gesture.

    Returns:
        str: Predicted label (e.g., 'A', 'B', etc.)
    """
    # Preprocess the image
    img = cv2.resize(image, (64, 64))
    img = img.reshape(1, 64, 64, 1)
    img = img.astype("float32") / 255.0

    # Predict
    predictions = model.predict(img)
    predicted_index = int(np.argmax(predictions))

    # Get the label from index
    predicted_label = labels.get(str(predicted_index), "Unknown")

    return predicted_label
