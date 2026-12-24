########################################
#  Poincare-Surface section diagram    #
########################################
# Tiago Francisco, Giovana Ramon, Lucas Soares, Othon Winter
# Data: 07/2025
# Python3
# Read me: This code creates an ML model to classify curves in PPS maps
# using CNN and given hyperparameter.
# Legend:
# chaos: chaotic class
# open: circulation class
# close: resonant class

# -----------------------
# Packages
# -----------------------
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing import image
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import matplotlib.pyplot as plt
import os
import shutil
import random

# -----------------------
# Input Folders
# -----------------------
base_dir = os.path.abspath('.')

classes = ["chaos", "open", "close"]

# New dataset folders
dataset_dir = os.path.join(base_dir, "dataset")
train_dir = os.path.join(dataset_dir, "train")
test_dir = os.path.join(dataset_dir, "test")

# Creating the class folders for train and test folders
for split in ["train", "test"]:
    for cls in classes:
        os.makedirs(os.path.join(dataset_dir, split, cls), exist_ok=True)

# Random split the dataset
SEED = 10
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

for cls in classes:

    # Read, list and random shuffle the images
    source_folder = os.path.join(base_dir, cls)
    images = os.listdir(source_folder)
    random.shuffle(images)

    split_index = int(0.8 * len(images))

    train_images = images[:split_index]
    test_images = images[split_index:]

    for img in train_images:
        shutil.copy(
            os.path.join(source_folder, img),
            os.path.join(train_dir, cls))

    for img in test_images:
        shutil.copy(
            os.path.join(source_folder, img),
            os.path.join(test_dir, cls))

# -----------------------
# Hyperparameters
# -----------------------
img_size = (128, 128)    
batch_size = 16
epochs = 25
learning_rate = 0.0001

# -----------------------------
# Train and Validation dataset
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    horizontal_flip=True,
    rotation_range=10,
    zoom_range=0.1)

train_generator = datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True)

val_generator = datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False)

# ----------------------------------
# Convolutional Neural Network (CNN)
# MobileNetV2
# ----------------------------------
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(img_size[0], img_size[1], 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
x = Dense(64, activation='relu')(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=learning_rate),
    loss='categorical_crossentropy',
    metrics=['accuracy'])

model.summary()

# -----------------------
# Training
# -----------------------
history = model.fit(train_generator, epochs=epochs, validation_data=val_generator)

# -----------------------
# Learning Curves
# -----------------------
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12,5))

# ---- Loss Curve ----
ax1.plot(history.history['loss'], label='Training Loss')
ax1.plot(history.history['val_loss'], label='Validation Loss')
ax1.set_ylabel('Loss', fontsize=16)
ax1.tick_params(axis='both', labelsize=14)   
ax1.legend()

# ---- Accuracy Curve ----
ax2.plot(history.history['accuracy'], label='Training Accuracy')
ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
ax2.set_xlabel('Epoch', fontsize=16)
ax2.set_ylabel('Accuracy', fontsize=16)
ax2.tick_params(axis='both', labelsize=14)  
ax2.legend()

plt.tight_layout()
plt.savefig("Learning_curve.png", dpi=300)
plt.close()

# -----------------------
# Saving the model
# -----------------------

model.save("poincare_classifier.keras")

# -----------------------
# Performance of ML model
# -----------------------
test_gen = ImageDataGenerator(rescale=1./255)

test_generator = test_gen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=1,
    class_mode='categorical',
    shuffle=False
)

# Predictions on test set
y_pred_prob = model.predict(test_generator)
y_pred = tf.argmax(y_pred_prob, axis=1).numpy()
y_true = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

# Metrics
acc = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print("\n Performance")
print("Accuracy :", acc)

# Per-class metrics
prec_per_class = precision_score(y_true, y_pred, average=None)
rec_per_class = recall_score(y_true, y_pred, average=None)
f1_per_class = f1_score(y_true, y_pred, average=None)

print("\n Metrics per Class")
for i, cls in enumerate(class_labels):
    print(f"\n Class: {cls}")
    print(f"  Precision: {prec_per_class[i]:.4f}")
    print(f"  Recall   : {rec_per_class[i]:.4f}")
    print(f"  F1-score : {f1_per_class[i]:.4f}")

print("\nConfusion Matrix:")
print(cm)

# -----------------------
# Plot Confusion Matrix
# -----------------------
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()

# Tick marks
tick_marks = np.arange(len(class_labels))
plt.xticks(tick_marks, class_labels, rotation=45, fontsize=14)  
plt.yticks(tick_marks, class_labels, fontsize=14)              

# Annotate cells
thresh = cm.max() / 2
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], "d"),
                 ha="center", va="center",
                 fontsize=14,  
                 color="white" if cm[i, j] > thresh else "black")

plt.ylabel('True Label', fontsize=16)
plt.xlabel('Predicted Label', fontsize=16)
plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

