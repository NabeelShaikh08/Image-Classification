"""
Predict the fracture type for a single X-ray image using the trained model.

Usage:
    python predict.py path/to/image.jpg

Preprocessing matches training (rescale 1./255) — do NOT also apply
VGG16's preprocess_input, that would double-process the pixels.
"""

import os
import sys

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_vgg16.h5")

# alphabetical order used by flow_from_directory -> class_indices
CLASS_NAMES = ["Oblique fracture", "Other", "Spiral Fracture"]


def predict(img_path):
    model = load_model(MODEL_PATH)

    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = x / 255.0                      # same scaling as training
    x = np.expand_dims(x, axis=0)

    output = model.predict(x)
    idx = int(np.argmax(output, axis=1)[0])
    confidence = float(output[0][idx])
    print(f"Prediction: {CLASS_NAMES[idx]} ({confidence:.2%} confidence)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        # fall back to a sample image from the dataset
        sample = os.path.join(
            BASE_DIR, "Bones-data", "test", "Spiral Fracture"
        )
        img_path = os.path.join(sample, sorted(os.listdir(sample))[0])
        print(f"No image given, using sample: {img_path}")
    else:
        img_path = sys.argv[1]
    predict(img_path)
