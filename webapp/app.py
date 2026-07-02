"""
BoneScan AI — Flask web app that showcases the VGG16 fracture classifier.

Upload an X-ray -> the trained model predicts Oblique vs Spiral fracture,
returned as JSON so the frontend can render an animated, no-reload result.

Preprocessing here matches TRAINING (rescale 1./255) — this is intentional
and differs from the Day 11 reference, which used VGG16 preprocess_input and
therefore fed the model differently scaled pixels than it was trained on.

Run:  python app.py   ->  http://localhost:8080
"""

import os
import uuid

import numpy as np
from flask import Flask, request, render_template, jsonify, url_for

# ------------------------------------------------------------------ config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "model", "model_vgg16.h5")
ALLOWED_EXT = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
MAX_MB = 10

# class order must match flow_from_directory (alphabetical)
# class order must match flow_from_directory (alphabetical):
# "Oblique fracture", "Other", "Spiral Fracture"
CLASS_NAMES = ["Oblique fracture", "Other", "Spiral Fracture"]

# what the user actually sees for each internal class
DISPLAY_NAMES = {
    "Oblique fracture": "Oblique fracture",
    "Other": "Not an X-ray",
    "Spiral Fracture": "Spiral Fracture",
}
CLASS_BLURB = {
    "Oblique fracture": "A diagonal break across the bone shaft, typically from an angled force.",
    "Spiral Fracture": "A twisting break that spirals around the bone, usually from a rotational force.",
    "Other": "This image doesn't look like a bone X-ray, so no fracture assessment was made. Please upload a bone X-ray.",
}

# secondary guard: if the model isn't at least this confident, treat the
# result as inconclusive rather than asserting a fracture type.
CONFIDENCE_THRESHOLD = 45.0  # percent

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

# ------------------------------------------------------------------ model
# Loaded lazily so the UI still runs before the model has been trained.
_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "model/model_vgg16.h5 not found — train the model first "
                "(run train.py) and place the .h5 in webapp/model/."
            )
        from tensorflow.keras.models import load_model
        _model = load_model(MODEL_PATH)
    return _model


def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ------------------------------------------------------------------ routes
@app.route("/")
def index():
    return render_template("index.html", model_ready=os.path.exists(MODEL_PATH))


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    if not file or file.filename == "":
        return jsonify(error="No file uploaded."), 400
    if not allowed(file.filename):
        return jsonify(error="Unsupported file type."), 400

    ext = file.filename.rsplit(".", 1)[1].lower()
    fname = f"{uuid.uuid4().hex}.{ext}"
    fpath = os.path.join(app.config["UPLOAD_FOLDER"], fname)
    file.save(fpath)

    try:
        model = get_model()
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 503

    from tensorflow.keras.preprocessing.image import img_to_array, load_img

    img = load_img(fpath, target_size=(224, 224))
    x = img_to_array(img) / 255.0          # match training scaling
    x = np.expand_dims(x, axis=0)

    preds = model.predict(x)[0]
    idx = int(np.argmax(preds))
    raw_label = CLASS_NAMES[idx]
    confidence = round(float(preds[idx]) * 100, 2)

    # full probability breakdown for the UI bars (using display names)
    probs = [
        {"name": DISPLAY_NAMES.get(CLASS_NAMES[i], CLASS_NAMES[i]),
         "value": round(float(p) * 100, 2)}
        for i, p in enumerate(preds)
    ]

    label = DISPLAY_NAMES.get(raw_label, raw_label)
    blurb = CLASS_BLURB.get(raw_label, "")

    # secondary guard: low confidence on a fracture verdict is inconclusive
    if raw_label != "Other" and confidence < CONFIDENCE_THRESHOLD:
        label = "Inconclusive"
        blurb = "The model isn't confident about this image. Please upload a clear bone X-ray."

    return jsonify(
        label=label,
        blurb=blurb,
        confidence=confidence,
        probabilities=probs,
        image_url=url_for("static", filename=f"uploads/{fname}"),
    )


if __name__ == "__main__":
    # PORT env var lets the same app run locally (8080) and on
    # Hugging Face Spaces (7860) without code changes.
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
