import streamlit as st
import numpy as np
from PIL import Image
import cv2
import av
import time

try:
    import tflite_runtime.interpreter as tflite   # server Linux
except ImportError:
    import tensorflow as tf
    tflite = tf.lite                               # máy local Windows

from streamlit_webrtc import webrtc_streamer, RTCConfiguration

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
    interpreter = tflite.Interpreter(model_path="phanloaihoa.tflite")
    interpreter.allocate_tensors()
    return interpreter

interpreter = load_my_model()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

flower_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

# =========================
# RTC CONFIGURATION
# =========================
RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

# =========================
# PREDICT FUNCTION
# =========================
def phanloai(img_object):
    img = img_object.resize((180, 180))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, 0)

    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])[0]

    e = np.exp(output - np.max(output))
    result = e / e.sum()

    label = flower_names[np.argmax(result)]
    confidence = np.max(result) * 100

    return label, confidence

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
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={"video": True, "audio": False}
)