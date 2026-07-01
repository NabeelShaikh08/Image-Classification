---
title: BoneScan Fracture Classifier
emoji: 🦴
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# BoneScan — Fracture Classifier Web App

A prototype that showcases a VGG16 transfer-learning model classifying bone
X-rays as **oblique** vs **spiral** fractures. Clean, professional UI with
drag-&-drop upload, live preview, and animated confidence bars. Flask backend.

## Run locally
```bash
cd webapp
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py            # → http://localhost:8080
```

## Deploy (Hugging Face Spaces, Docker SDK)
The included `Dockerfile` runs the app on port 7860 via gunicorn. The trained
model (`model/model_vgg16.h5`) is uploaded to the Space via Git LFS.

## Notes
- Preprocessing uses `1./255` scaling to match how the model was trained.
- Predictions go through an async `/predict` JSON endpoint.
- Port is configurable via the `PORT` env var (8080 local, 7860 on Spaces).
- Prototype only — not a medical diagnostic tool.
