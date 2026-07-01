# Bone Fracture Image Classification (VGG16 transfer learning)

Local version of Day 10 from entbappy/Computer-Vision-for-Developers.
Classifies bone X-rays into **Oblique fracture** vs **Spiral Fracture**.

## Contents
- `train.py` — trains the model, saves `model_vgg16.h5` + loss/accuracy plots
- `predict.py` — predicts the class for a single image
- `Image_Classification.ipynb` / `Pretrained_models_in_CNN.ipynb` — original notebooks (Colab paths, unmodified)
- `Bones-data/` — dataset (train/test, 2 classes)

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Train (produces the model)
The trained model is NOT included in the source repo — you generate it here:
```bash
python train.py
```
On a CPU this is slow but doable (small dataset: ~143 train / 28 test images).

## Predict
```bash
python predict.py "Bones-data/test/Spiral Fracture/<some-image>.jpg"
```

## Notes vs. the original notebook
- Paths are local/relative instead of Colab `/content/`.
- Fixed a preprocessing inconsistency: the notebook scaled by `1/255` during
  training but also applied VGG16 `preprocess_input` at inference. Here inference
  uses the same `1/255` scaling as training.
- Class mapping matches `flow_from_directory` alphabetical order.
