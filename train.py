"""
Transfer learning with VGG16 to classify bone-fracture X-rays
(Oblique fracture vs Spiral Fracture).

Local, cleaned-up version of the Day 10 notebook:
- paths are relative to this folder (no Colab /content/ paths)
- VGG16 convolutional base is frozen; only a new classifier head is trained
- preprocessing is consistent between training and inference (rescale 1./255)

Run:  python train.py
Output: model_vgg16.h5, plus loss/accuracy plots.
"""

import os
from glob import glob

import matplotlib.pyplot as plt
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

# --- config ---
IMAGE_SIZE = [224, 224]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(BASE_DIR, "Bones-data", "train")
VALID_PATH = os.path.join(BASE_DIR, "Bones-data", "test")
EPOCHS = 10
BATCH_SIZE = 32
MODEL_OUT = os.path.join(BASE_DIR, "model_vgg16.h5")

# --- model: frozen VGG16 base + new head ---
vgg16 = VGG16(input_shape=IMAGE_SIZE + [3], weights="imagenet", include_top=False)
for layer in vgg16.layers:
    layer.trainable = False

num_of_class = len(glob(os.path.join(TRAIN_PATH, "*")))
print(f"Number of classes: {num_of_class}")

model = Sequential()
model.add(vgg16)
model.add(Flatten())
model.add(Dense(256, activation="relu"))
model.add(Dense(num_of_class, activation="softmax"))
model.summary()

model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

# --- data ---
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

training_set = train_datagen.flow_from_directory(
    TRAIN_PATH, target_size=(224, 224), batch_size=BATCH_SIZE, class_mode="categorical"
)
test_set = test_datagen.flow_from_directory(
    VALID_PATH, target_size=(224, 224), batch_size=BATCH_SIZE, class_mode="categorical"
)

# save the class index -> name mapping so prediction isn't hardcoded
print("Class indices:", training_set.class_indices)

# --- train ---
r = model.fit(
    training_set,
    validation_data=test_set,
    epochs=EPOCHS,
    steps_per_epoch=len(training_set),
    validation_steps=len(test_set),
)

# --- plots ---
plt.plot(r.history["loss"], label="train loss")
plt.plot(r.history["val_loss"], label="val loss")
plt.legend()
plt.savefig(os.path.join(BASE_DIR, "LossVal_loss.png"))
plt.clf()

plt.plot(r.history["accuracy"], label="train acc")
plt.plot(r.history["val_accuracy"], label="val acc")
plt.legend()
plt.savefig(os.path.join(BASE_DIR, "AccVal_acc.png"))
plt.clf()

# --- evaluate & save ---
print("Evaluation:", model.evaluate(test_set))
model.save(MODEL_OUT)
print(f"Saved model to {MODEL_OUT}")
