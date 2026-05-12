import os
import numpy as np
import tensorflow as tf
import streamlit as st
from keras.models import load_model
from PIL import Image

# import av
import cv2
# from streamlit_webrtc import webrtc_streamer

st.set_page_config(page_title="Flower Classifier", page_icon="🌸")
st.header("Phân loại hoa cùng AI 🌸")

# =========================
# LOAD MODEL (CACHE)
# =========================
@st.cache_resource
def load_my_model():
    return load_model("phanloaihoa.keras")

model = load_my_model()

flower_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']


# =========================
# PREDICT FUNCTION
# =========================
def phanloai(img_object):

    img = img_object.resize((180, 180))

    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, 0)

    prediction = model.predict(img_array, verbose=0)

    result = tf.nn.softmax(prediction[0])

    class_name = flower_names[np.argmax(result)]
    score = np.max(result) * 100

    return class_name, score


# =========================
# CAMERA SNAP (giữ lại)
# =========================
camera = st.camera_input("Chụp ảnh hoa")

if camera:
    image = Image.open(camera)
    st.image(image)

    label, confidence = phanloai(image)

    st.success(f"Dự đoán: {label}")
    st.info(f"{confidence:.2f}%")


# =========================
# REALTIME STREAM (FIXED)
# # =========================
# st.subheader("Realtime Camera 🌸")

# def process(frame):

#     img = frame.to_ndarray(format="bgr24")

#     rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#     image = Image.fromarray(rgb)

#     label, confidence = phanloai(image)

#     text = f"{label} ({confidence:.1f}%)"

#     cv2.putText(img, text, (30, 50),
#                 cv2.FONT_HERSHEY_SIMPLEX,
#                 1, (0,255,0), 2)

#     return av.VideoFrame.from_ndarray(img, format="bgr24")


# webrtc_streamer(
#     key="flower-realtime",
#     video_frame_callback=process,
#     media_stream_constraints={"video": True, "audio": False}
# )


# =========================
# FILE UPLOAD
# =========================
upload_file = st.file_uploader("Chọn ảnh...", type=["jpg", "png", "jpeg"])

if upload_file:
    image = Image.open(upload_file)
    st.image(image)

    label, confidence = phanloai(image)

    st.success(label)
    st.info(f"{confidence:.2f}%")