import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from keras import layers
from keras.applications import MobileNetV2
from keras.applications.mobilenet_v2 import preprocess_input
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix

# ---------------- CONFIG ----------------
BASE_DIR = 'images/'
IMG_SIZE = 180
BATCH = 32
SEED = 123
EPOCHS_P1 = 20
EPOCHS_P2 = 30
FINE_TUNE_LAYERS = 50

tf.keras.utils.set_random_seed(SEED)

# ---------------- 1. ĐỌC DỮ LIỆU ----------------
for d in sorted(os.listdir(BASE_DIR)):
    print(f"{d}: {len(os.listdir(os.path.join(BASE_DIR, d)))} images")

train_ds = tf.keras.utils.image_dataset_from_directory(
    BASE_DIR, seed=SEED, validation_split=0.2, subset='training',
    batch_size=BATCH, image_size=(IMG_SIZE, IMG_SIZE))
val_ds = tf.keras.utils.image_dataset_from_directory(
    BASE_DIR, seed=SEED, validation_split=0.2, subset='validation',
    batch_size=BATCH, image_size=(IMG_SIZE, IMG_SIZE))

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

# ---------------- 2. AUGMENTATION ----------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
    layers.RandomTranslation(0.1, 0.1),
], name="data_augmentation")

# Visualize ảnh gốc + augmentation
for images, labels in train_ds.take(1):
    plt.figure(figsize=(10, 10))
    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype('uint8'))
        plt.title(class_names[labels[i]])
        plt.axis('off')
    plt.suptitle("Sample Training Images")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 10))
    for i in range(9):
        aug = data_augmentation(images, training=True)  # mỗi lần augment lại từ ảnh gốc
        plt.subplot(3, 3, i + 1)
        plt.imshow(np.clip(aug[0].numpy(), 0, 255).astype('uint8'))
        plt.axis('off')
    plt.suptitle("Augmented Images (cùng 1 ảnh gốc)")
    plt.tight_layout()
    plt.show()

# ---------------- 3. PIPELINE ----------------
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# ---------------- 4. MODEL ----------------
base_model = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                         include_top=False, weights='imagenet')
base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)
x = preprocess_input(x)                      # [-1, 1] đúng chuẩn MobileNetV2
x = base_model(x, training=False)            # giữ BN ở inference mode
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes)(x)       # logits
model = tf.keras.Model(inputs, outputs)

loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def make_callbacks(ckpt_path, es_patience):
    return [
        EarlyStopping(monitor='val_loss', patience=es_patience,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                          min_lr=1e-7, verbose=1),
        ModelCheckpoint(ckpt_path, monitor='val_loss',
                        save_best_only=True, verbose=1),
    ]

# ---------------- 5. PHASE 1 ----------------
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss=loss_fn, metrics=['accuracy'])
model.summary()

print("\n===== PHASE 1: Train top layers =====")
history1 = model.fit(train_ds, epochs=EPOCHS_P1, validation_data=val_ds,
                     callbacks=make_callbacks("best_phase1.keras", 5))
p1_epochs = len(history1.epoch)

# ---------------- 6. PHASE 2: FINE-TUNE ----------------
print("\n===== PHASE 2: Fine-tuning =====")
base_model.trainable = True
for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
    layer.trainable = False
for layer in base_model.layers[-FINE_TUNE_LAYERS:]:
    # giữ BN đóng băng để không phá thống kê pretrained
    layer.trainable = not isinstance(layer, layers.BatchNormalization)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),   # compile lại sau khi đổi trainable
              loss=loss_fn, metrics=['accuracy'])

history2 = model.fit(train_ds, epochs=p1_epochs + EPOCHS_P2,
                     initial_epoch=p1_epochs, validation_data=val_ds,
                     callbacks=make_callbacks("best_phase2.keras", 7))

# ---------------- 7. BIỂU ĐỒ ----------------
hist = {k: history1.history[k] + history2.history[k] for k in history1.history}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (m, title) in zip(axes, [('accuracy', 'Accuracy'), ('loss', 'Loss')]):
    ax.plot(hist[m], label=f'Train {title}', color='steelblue')
    ax.plot(hist[f'val_{m}'], label=f'Val {title}', color='darkorange')
    ax.axvline(p1_epochs - 1, color='gray', linestyle='--', label='Fine-tune start')
    ax.set_title(title); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)
plt.suptitle("Training History (Phase 1 + Fine-tuning)")
plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
plt.show()

# ---------------- 8. ĐÁNH GIÁ ----------------
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"\nVal Accuracy: {val_acc*100:.2f}% | Val Loss: {val_loss:.4f}")

y_true, y_pred = [], []
for imgs, lbls in val_ds:
    y_true.extend(lbls.numpy())
    y_pred.extend(np.argmax(model.predict(imgs, verbose=0), axis=1))

print("\n", classification_report(y_true, y_pred, target_names=class_names, digits=3))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7, 6))
plt.imshow(cm, cmap='Blues')
plt.xticks(range(num_classes), class_names, rotation=45, ha='right')
plt.yticks(range(num_classes), class_names)
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, cm[i, j], ha='center', va='center',
                 color='white' if cm[i, j] > cm.max() / 2 else 'black')
plt.xlabel('Predicted'); plt.ylabel('True'); plt.title('Confusion Matrix')
plt.colorbar(); plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# ---------------- 9. DỰ ĐOÁN ----------------
def phanloai(image_path, top_k=3):
    img = tf.keras.utils.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = tf.expand_dims(tf.keras.utils.img_to_array(img), 0)   # [0,255], preprocess nằm trong model
    probs = tf.nn.softmax(model.predict(arr, verbose=0)[0]).numpy()
    idx = np.argsort(probs)[::-1][:top_k]
    return [(class_names[i], float(probs[i] * 100)) for i in idx]

# ---------------- 10. LƯU ----------------
model.save("mo_hinh_phanloai_hoa.keras")
print("Model saved: mo_hinh_phanloai_hoa.keras")