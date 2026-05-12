# Chạy file này 1 lần trên máy local để convert model
# python convert_model.py

import tensorflow as tf

print("Loading model...")
model = tf.keras.models.load_model("phanloaihoa.keras")

print("Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("phanloaihoa.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Done! File phanloaihoa.tflite đã được tạo")