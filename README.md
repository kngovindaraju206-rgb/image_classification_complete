# ============================================================
# Image Classification with CNN — TensorFlow/Keras
# For Google Colab
# ============================================================

# Step 1: Mount Google Drive and setup environment
from google.colab import drive
drive.mount('/content/drive')

# Install required packages (if needed)
!pip install opencv-python-headless matplotlib tensorflow pandas scikit-learn pillow

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import tensorflow as tf
from tensorflow.keras import applications, callbacks, layers, models

# ── Config for Colab ──────────────────────────────────────────────────
# Update these paths for your Google Drive structure
IMAGE_DIR = "/content/drive/MyDrive/dataset/dataset/dataset/Classification/images"  # Change to your images path
LABEL_CSV  = "/content/drive/MyDrive/dataset/dataset/dataset/Classification/image_label.csv"  # Change to your CSV path
MODEL_SAVE = "/content/drive/MyDrive/classification_best_model.h5"
OUTPUT_DIR = "/content/drive/MyDrive/classification_outputs"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE   = (260, 260)
BATCH_SIZE = 16
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 15
SEED       = 42
AUTOTUNE   = tf.data.AUTOTUNE

print(f"TensorFlow : {tf.__version__} | GPU: {bool(tf.config.list_physical_devices('GPU'))}")
if tf.config.list_physical_devices('GPU'):
    print(f"GPU Details: {tf.config.experimental.get_device_details(tf.config.list_physical_devices('GPU')[0])}")

# Check if dataset exists
if not os.path.exists(IMAGE_DIR):
    print(f"\nERROR: Images directory not found at {IMAGE_DIR}")
    print("\nPlease upload your classification dataset to Google Drive and update paths")
    print("Expected structure:")
    print(f"{IMAGE_DIR}/")
    print("  ├── image1.png")
    print("  ├── image2.png")
    print("  └── ...")
    print(f"\nCSV file should be at: {LABEL_CSV}")
    print("CSV should have columns: 'image_name' and 'plane' (or 'label')")
    exit(1)

if not os.path.exists(LABEL_CSV):
    print(f"\nERROR: Label CSV not found at {LABEL_CSV}")
    exit(1)

# ── 1. Load & match labels ───────────────────────────────────
df = pd.read_csv(LABEL_CSV)
# Normalize CSV headers to lowercase, then map the known label column to `label`.
df.columns = [c.strip().lower() for c in df.columns]
if "plane" in df.columns and "label" not in df.columns:
    df = df.rename(columns={"plane": "label"})

# Append the image file extension to match the PNG filenames in the image directory.
# Check if 'image_name' column exists, if not, try different common names
if 'image_name' not in df.columns:
    # Try to find column containing image names
    possible_name_cols = ['filename', 'file_name', 'image', 'img_name', 'name']
    for col in possible_name_cols:
        if col in df.columns:
            df = df.rename(columns={col: "image_name"})
            break
    else:
        print("ERROR: Could not find image name column in CSV")
        print(f"Available columns: {df.columns.tolist()}")
        exit(1)

df["path"] = df["image_name"].apply(lambda n: os.path.join(IMAGE_DIR, f"{n}.png"))
# Also try without extension if .png not found
df["path"] = df["path"].apply(lambda p: p if os.path.exists(p) else p.replace('.png', '.jpg'))
df["path"] = df["path"].apply(lambda p: p if os.path.exists(p) else p.replace('.jpg', '.jpeg'))
df = df[df["path"].apply(os.path.exists)].reset_index(drop=True)

if len(df) == 0:
    print("ERROR: No images found! Please check image names and extensions")
    exit(1)

print(f"Dataset size  : {len(df)} images")
print(f"Classes found : {sorted(df['label'].unique())}\n")

# ── 2. Load & preprocess images ──────────────────────────────
def load_image(path):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    return np.array(img, dtype=np.float32)

print("Loading images...")
X = np.stack([load_image(p) for p in df["path"]])    # (N, 260, 260, 3)
print(f"Images loaded: {X.shape}")

# ── 3. Encode labels ─────────────────────────────────────────
le = LabelEncoder()
y  = le.fit_transform(df["label"])                    # integer codes
num_classes = len(le.classes_)
print(f"Number of classes: {num_classes}")
print(f"Class mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ── 4. Train / test split (80:20) ────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=SEED, stratify=y_train
)
print(f"Train: {len(X_train)}  |  Val: {len(X_val)}  |  Test: {len(X_test)}\n")

# ── 5. Prepare tf.data pipelines ──────────────────────────────
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomTranslation(0.12, 0.12),
    layers.RandomContrast(0.14),
], name="data_augmentation")

def preprocess_input(image, label):
    # EfficientNet preprocessing expects values in range [-1, 1] or specific normalization
    # For EfficientNetB2, we use the built-in preprocess_input
    image = applications.efficientnet.preprocess_input(image)
    return image, label

def make_dataset(images, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(images), seed=SEED)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)
    ds = ds.map(preprocess_input, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).cache().prefetch(AUTOTUNE)
    return ds

train_ds = make_dataset(X_train, y_train, training=True)
val_ds = make_dataset(X_val, y_val)
test_ds = make_dataset(X_test, y_test)

# ── 6. CNN model ─────────────────────────────────────────────
def build_model(num_classes):
    base_model = applications.EfficientNetB2(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMG_SIZE, 3),
        pooling="avg",
    )
    base_model.trainable = False

    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        data_augmentation,
        base_model,
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(512, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model

print("\nBuilding model...")
model, base_model = build_model(num_classes)
model.summary()

# Use class weights to mitigate label imbalance.
class_counts = np.bincount(y_train)
class_weight = {
    i: len(y_train) / (len(class_counts) * count)
    for i, count in enumerate(class_counts)
}
print("Class weights:", class_weight)

# Update callbacks to save to Google Drive
callbacks_list = [
    callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    callbacks.ModelCheckpoint(MODEL_SAVE, monitor="val_accuracy", save_best_only=True, verbose=1),
]

print("\nTraining initial layers...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weight,
    callbacks=callbacks_list,
    verbose=1,
)

# ── 7. Fine-tune the top of the pre-trained network ───────────
print("\nFine-tuning top layers...")
base_model.trainable = True
# Freeze first 80 layers (you can adjust this number)
for layer in base_model.layers[:-80]:
    layer.trainable = False

# Recompile with lower learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-6),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=len(history.history['loss']),
    class_weight=class_weight,
    callbacks=callbacks_list,
    verbose=1,
)

# Combine history for plotting
for key in history_fine.history:
    history.history[key] = history.history[key] + history_fine.history[key]

# ── 7. Training curves ───────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"],     label="Train")
axes[0].plot(history.history["val_accuracy"], label="Val")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["loss"],     label="Train")
axes[1].plot(history.history["val_loss"], label="Val")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=200)
plt.close()
print(f"Training curves saved to {OUTPUT_DIR}/training_curves.png")

# ── 8. Evaluate on test set ──────────────────────────────────
# Load the best checkpoint saved during training for the final evaluation.
model.load_weights(MODEL_SAVE)

test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print("\n" + "="*45)
print("TEST SET RESULTS")
print("="*45)
print(f"Test Accuracy : {test_acc:.4f}")
print(f"Test Loss     : {test_loss:.4f}")
print("="*45)

# ── 9. Classification report & confusion matrix ──────────────
y_pred = np.argmax(model.predict(test_ds), axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Save classification report to file
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), 'w') as f:
    f.write(classification_report(y_test, y_pred, target_names=le.classes_))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=200)
plt.close()
print(f"Confusion matrix saved to {OUTPUT_DIR}/confusion_matrix.png")

# ── 10. Sample predictions ───────────────────────────────────
num_samples = min(10, len(X_test))
indices     = np.random.choice(len(X_test), num_samples, replace=False)

# Calculate number of rows and columns for subplot
n_cols = 5
n_rows = (num_samples + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3*n_rows))
if n_rows == 1:
    axes = axes.flatten()
else:
    axes = axes.flatten()

def display_image(image):
    if image.dtype == np.uint8:
        return image
    if image.max() > 1.0:
        image = np.clip(image, 0, 255).astype(np.uint8)
    else:
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return image

for i, idx in enumerate(indices):
    true_label  = le.classes_[y_test[idx]]
    pred_label  = le.classes_[y_pred[idx]]
    color       = "green" if true_label == pred_label else "red"

    axes[i].imshow(display_image(X_test[idx]))
    axes[i].set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=9)
    axes[i].axis("off")

# Hide any unused subplots
for i in range(len(indices), len(axes)):
    axes[i].axis('off')

plt.suptitle("Sample Predictions (green=correct, red=wrong)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sample_predictions.png"), dpi=200)
plt.close()
print(f"Sample predictions saved to {OUTPUT_DIR}/sample_predictions.png")

# ── 11. Save label encoder for later use ──────────────────────
import joblib
joblib.dump(le, os.path.join(OUTPUT_DIR, 'label_encoder.pkl'))
print(f"Label encoder saved to {OUTPUT_DIR}/label_encoder.pkl")

# ── 12. Function to predict single image ──────────────────────
def predict_single_image(image_path, model, label_encoder):
    """Predict class for a single image"""
    # Load and preprocess image
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img, dtype=np.float32)
    img_array = applications.efficientnet.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array, verbose=0)
    pred_class_idx = np.argmax(predictions[0])
    pred_class = label_encoder.classes_[pred_class_idx]
    confidence = predictions[0][pred_class_idx]

    return pred_class, confidence

# Example usage (uncomment to test)
# test_image_path = "/content/drive/MyDrive/Classification/images/sample.png"
# pred_class, confidence = predict_single_image(test_image_path, model, le)
# print(f"Predicted class: {pred_class} (confidence: {confidence:.4f})")

print(f"\n{'='*45}")
print(f"All outputs saved to: {OUTPUT_DIR}")
print(f"Model saved to: {MODEL_SAVE}")
print(f"Label encoder saved to: {OUTPUT_DIR}/label_encoder.pkl")
print(f"{'='*45}")

print("\nTo predict on a new image:")
print("  pred_class, confidence = predict_single_image('your_image.png', model, le)")
print("  print(f'Predicted: {pred_class} (confidence: {confidence:.4f})')")

# Optional: Display sample output in Colab
from IPython.display import Image as IPImage, display
print("\nDisplaying sample output in Colab...")
display(IPImage(os.path.join(OUTPUT_DIR, "sample_predictions.png")))
