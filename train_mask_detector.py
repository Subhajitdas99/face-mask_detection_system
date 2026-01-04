# train_mask_detector.py
# --------------------------------------------
# Face Mask Detection - Training Script
# Uses MobileNetV2 + ImageDataGenerator
# RAM-safe | GPU-ready | Production-grade
# --------------------------------------------

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# -------------------------------
# GPU MEMORY SAFETY (IMPORTANT)
# -------------------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ GPU enabled with memory growth")
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ GPU not found, using CPU")

# -------------------------------
# PATHS & PARAMETERS
# -------------------------------
TRAIN_DIR = "dataset/train"
VAL_DIR   = "dataset/val"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "mask_detector.model")

IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 10
INIT_LR = 1e-4

os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------
# DATA GENERATORS (NO RAM OVERLOAD)
# -------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# -------------------------------
# MODEL: MobileNetV2
# -------------------------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(IMG_SIZE, IMG_SIZE, 3))
)

# Freeze base model
for layer in base_model.layers:
    layer.trainable = False

# Custom head
head = base_model.output
head = AveragePooling2D(pool_size=(5, 5))(head)
head = Flatten()(head)
head = Dense(128, activation="relu")(head)
head = Dropout(0.5)(head)
head = Dense(2, activation="softmax")(head)

model = Model(inputs=base_model.input, outputs=head)

# -------------------------------
# COMPILE
# -------------------------------
opt = Adam(learning_rate=INIT_LR)
model.compile(
    optimizer=opt,
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------
# TRAIN
# -------------------------------
print("\n🚀 Starting training...\n")

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS
)

# -------------------------------
# SAVE MODEL
# -------------------------------
model.save(MODEL_PATH)
print(f"\n✅ Model saved to: {MODEL_PATH}")
