import os
import numpy as np
import matplotlib.pyplot as plt

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from keras import layers
from keras.applications import MobileNetV2
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ============================================================
# 1. ĐỌC DỮ LIỆU
# ============================================================
count = 0
dirs = os.listdir("images/")
for dir in dirs:
    files = list(os.listdir('images/' + dir))
    print(dir + ' Folder has ' + str(len(files)) + ' images')
    count += len(files)
print("image folder has " + str(count) + ' images')

base_dir = 'images/'
img_size = 180
batch = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    base_dir,
    seed=123,
    validation_split=0.2,
    subset='training',
    batch_size=batch,
    image_size=(img_size, img_size)
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    base_dir,
    seed=123,
    validation_split=0.2,
    subset='validation',
    batch_size=batch,
    image_size=(img_size, img_size)
)

flower_names = train_ds.class_names
num_classes = len(flower_names)
print("Classes:", flower_names)

# ============================================================
# 2. VISUALIZE MẪU ẢNH GỐC
# ============================================================
plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1):
    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype('uint8'))
        plt.title(flower_names[labels[i]])
        plt.axis('off')
plt.suptitle("Sample Training Images", fontsize=14)
plt.tight_layout()
plt.show()

# ============================================================
# 3. TĂNG CƯỜNG DỮ LIỆU (Data Augmentation mạnh hơn)
# ============================================================
data_augmentation = tf.keras.Sequential([
    layers.Input(shape=(img_size, img_size, 3)),
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
    layers.RandomTranslation(0.1, 0.1),
], name="data_augmentation")

# Visualize ảnh sau augmentation
plt.figure(figsize=(10, 10))
for images, labels in train_ds.take(1):
    aug_images = images
    for i in range(9):
        aug_images = data_augmentation(aug_images)
        plt.subplot(3, 3, i + 1)
        plt.imshow(aug_images[0].numpy().astype('uint8'))
        plt.axis('off')
plt.suptitle("Augmented Images", fontsize=14)
plt.tight_layout()
plt.show()

# ============================================================
# 4. PIPELINE DỮ LIỆU
# ============================================================
autotune = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=autotune)
val_ds = val_ds.cache().prefetch(buffer_size=autotune)

# ============================================================
# 5. XÂY DỰNG MÔ HÌNH VỚI TRANSFER LEARNING (MobileNetV2)
# ============================================================
# Load pretrained MobileNetV2, bỏ phần đầu (include_top=False)
base_model = MobileNetV2(
    input_shape=(img_size, img_size, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Đóng băng toàn bộ base model lúc đầu

# Xây model
inputs = tf.keras.Input(shape=(img_size, img_size, 3))
x = data_augmentation(inputs)
x = layers.Rescaling(1. / 255)(x)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
outputs = Dense(num_classes)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

model.summary()

# ============================================================
# 6. CALLBACKS
# ============================================================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

lr_scheduler = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "best_model_phase1.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# ============================================================
# 7. PHASE 1: HUẤN LUYỆN ĐẦU MODEL (base model đóng băng)
# ============================================================
print("\n========== PHASE 1: Training top layers ==========")
history1 = model.fit(
    train_ds,
    epochs=20,
    validation_data=val_ds,
    callbacks=[early_stop, lr_scheduler, checkpoint]
)

# ============================================================
# 8. PHASE 2: FINE-TUNING (mở đóng băng base model)
# ============================================================
print("\n========== PHASE 2: Fine-tuning ==========")
base_model.trainable = True

# Chỉ fine-tune 50 layer cuối để tránh mất đặc trưng ban đầu
for layer in base_model.layers[:-50]:
    layer.trainable = False

# Dùng learning rate nhỏ hơn để không phá vỡ trọng số pretrained
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

early_stop2 = EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True,
    verbose=1
)

checkpoint2 = ModelCheckpoint(
    "best_model_phase2.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

history2 = model.fit(
    train_ds,
    epochs=30,
    validation_data=val_ds,
    callbacks=[early_stop2, lr_scheduler, checkpoint2]
)

# ============================================================
# 9. GỘP LỊCH SỬ HUẤN LUYỆN 2 PHASE
# ============================================================
def merge_history(h1, h2):
    merged = {}
    for key in h1.history:
        merged[key] = h1.history[key] + h2.history[key]
    return merged

history_all = merge_history(history1, history2)
phase1_len = len(history1.history['accuracy'])

# ============================================================
# 10. VẼ BIỂU ĐỒ KẾT QUẢ
# ============================================================
plt.figure(figsize=(14, 5))

# Accuracy
plt.subplot(1, 2, 1)
plt.plot(history_all['accuracy'], label='Train Accuracy', color='steelblue')
plt.plot(history_all['val_accuracy'], label='Val Accuracy', color='darkorange')
plt.axvline(x=phase1_len - 1, color='gray', linestyle='--', label='Fine-tune start')
plt.title('Accuracy', fontsize=13)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# Loss
plt.subplot(1, 2, 2)
plt.plot(history_all['loss'], label='Train Loss', color='steelblue')
plt.plot(history_all['val_loss'], label='Val Loss', color='darkorange')
plt.axvline(x=phase1_len - 1, color='gray', linestyle='--', label='Fine-tune start')
plt.title('Loss', fontsize=13)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.suptitle("Training History (Phase 1 + Fine-tuning)", fontsize=14)
plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
plt.show()

# ============================================================
# 11. ĐÁNH GIÁ TRÊN TẬP VALIDATION
# ============================================================
print("\n========== Evaluation on Validation Set ==========")
val_loss, val_acc = model.evaluate(val_ds)
print(f"Val Accuracy: {val_acc * 100:.2f}%")
print(f"Val Loss: {val_loss:.4f}")

# ============================================================
# 12. HÀM DỰ ĐOÁN
# ============================================================
def phanloai(imagepath):
    input_image = tf.keras.utils.load_img(imagepath, target_size=(img_size, img_size))
    input_image_array = tf.keras.utils.img_to_array(input_image)
    input_image_exp_dim = tf.expand_dims(input_image_array, 0)
    prediction = model.predict(input_image_exp_dim, verbose=0)
    result = tf.nn.softmax(prediction[0])
    class_name = flower_names[np.argmax(result)]
    confidence = np.max(result) * 100
    output = f"The image is '{class_name}' with {confidence:.2f}% confidence"
    return output

# Test thử (đổi đường dẫn nếu cần)
# print(phanloai('samples/sun.jpg'))

# ============================================================
# 13. LƯU MÔ HÌNH
# ============================================================
model.save("mo_hinh_phanloai_hoa_v2.keras")
print("\nModel saved: mo_hinh_phanloai_hoa_v2.keras")
print("Training complete!")