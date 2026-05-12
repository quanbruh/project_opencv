import streamlit as st
import numpy as np
import tensorflow as tf
from keras.models import load_model
from PIL import Image

import cv2
import av
import time
from streamlit_webrtc import webrtc_streamer, RTCConfiguration  # ← thêm RTCConfiguration vào đây

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Flower Classifier", page_icon="🌸")
st.title("🌸 Phân loại hoa cùng AI")

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_my_model():
    return load_model("phanloaihoa.keras")

model = load_my_model()

flower_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

# =========================
# RTC CONFIGURATION  ← thêm block này
# =========================
RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

# =========================
# PREDICT FUNCTION
# =========================
def phanloai(img_object):
    img = img_object.resize((180, 180))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, 0)
    prediction = model.predict(img_array, verbose=0)
    result = tf.nn.softmax(prediction[0])
    label = flower_names[np.argmax(result)]
    confidence = np.max(result) * 100
    return label, confidence


# =========================
# UPLOAD IMAGE
# =========================
st.header("📂 Upload ảnh")

upload_file = st.file_uploader("Chọn ảnh", type=["jpg", "png", "jpeg"])

if upload_file:
    image = Image.open(upload_file)
    st.image(image, caption="Ảnh upload", width=300)
    label, conf = phanloai(image)
    st.success(f"{label}")
    st.info(f"{conf:.2f}%")


# =========================
# CAMERA SNAPSHOT
# =========================
st.header("📸 Camera chụp ảnh")

camera = st.camera_input("Chụp ảnh hoa")

if camera:
    image = Image.open(camera)
    st.image(image, width=300)
    label, conf = phanloai(image)
    st.success(f"{label}")
    st.info(f"{conf:.2f}%")


# =========================
# REALTIME CAMERA
# =========================
st.header("🎥 Realtime Camera AI")

last_time = 0

def process(frame):
    global last_time

    img = frame.to_ndarray(format="bgr24")

    now = time.time()
    if now - last_time < 0.1:
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    last_time = now

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)

    label, conf = phanloai(image)

    text = f"{label} ({conf:.1f}%)"

    cv2.putText(img, text, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    return av.VideoFrame.from_ndarray(img, format="bgr24")


webrtc_streamer(
    key="flower-realtime",
    video_frame_callback=process,
    rtc_configuration=RTC_CONFIGURATION,        # ← thêm dòng này
    media_stream_constraints={"video": True, "audio": False}
)