# BoneScan AI — Fracture Classifier Web App

A polished prototype UI that showcases the VGG16 transfer-learning model
(Oblique vs Spiral fracture). Modern dark + glassmorphism design, drag-&-drop
upload, live preview, and animated confidence bars — no page reloads.

Flask backend, custom HTML/CSS/JS frontend. Inspired by Day 11 but rebuilt
with its own structure, a JSON prediction API, and a different design.

## Structure
```
webapp/
├── app.py                  # Flask server + /predict JSON endpoint
├── requirements.txt
├── model/                  # put model_vgg16.h5 HERE  ← required to run predictions
├── templates/index.html    # single-page UI
└── static/
    ├── css/style.css
    ├── js/main.js
    └── uploads/            # uploaded images land here
```

## Prerequisites
1. **The trained model.** Copy `model_vgg16.h5` into `webapp/model/`.
   It's produced by training (`../train.py`) — it is NOT downloaded.
   The UI will load without it, but predictions return an error until it's present.
2. **Python 3.10–3.12** (TensorFlow does not support 3.13 yet).

## Run
```bash
cd webapp
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open http://localhost:8080

## Notes / differences from Day 11
- **Preprocessing fixed:** uses `1./255` scaling to match how the model was
  trained (Day 11 used VGG16 `preprocess_input`, which mismatched training).
- Predictions go through an async `/predict` JSON endpoint → animated UI,
  full per-class probability breakdown, drag-&-drop + preview.
- Uploaded files get unique names (uuid) instead of raw filenames.
- Graceful handling when the model file is missing.
```
```
