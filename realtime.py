import os
import numpy as np
import tensorflow as tf
from keras.models import load_model
import streamlit as st
from PIL import Image
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import threading

st.set_page_config(page_title="Flower Classifier", page_icon="🌸")
st.header("Phân loại hoa cùng AI 🌸")

@st.cache_resource
def load_my_model():
    return load_model("mo_hinh_phanloai_hoa_v2.keras")

model = load_my_model()
flower_names = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']


def phanloai(img_object):
    img = img_object.resize((180, 180))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    prediction = model.predict(img_array, verbose=0)
    result = tf.nn.softmax(prediction[0])
    class_name = flower_names[np.argmax(result)]
    score = float(np.max(result) * 100)
    return class_name, score


# ──────────────────────────────────────────────
# REAL-TIME: dùng streamlit-webrtc
# ──────────────────────────────────────────────

class FlowerProcessor(VideoProcessorBase):
    def __init__(self):
        self.result_label = "Đang chờ..."
        self.result_score = 0.0
        self._lock = threading.Lock()
        self._frame_count = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_image()          # PIL Image (RGB)

        # Chỉ predict mỗi 10 frame để không lag
        self._frame_count += 1
        if self._frame_count % 10 == 0:
            label, score = phanloai(img)
            with self._lock:
                self.result_label = label
                self.result_score = score

        return frame                    # trả frame gốc (không vẽ lên)


st.subheader("📷 Real-time (camera tự động)")

RTC_CONFIG = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
})

ctx = webrtc_streamer(
    key="flower-realtime",
    video_processor_factory=FlowerProcessor,
    rtc_configuration=RTC_CONFIG,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

# Hiện kết quả real-time bên dưới video
if ctx.video_processor:
    result_placeholder = st.empty()
    score_placeholder   = st.empty()
    progress_placeholder = st.empty()

    import time
    while ctx.state.playing:
        with ctx.video_processor._lock:
            label = ctx.video_processor.result_label
            score = ctx.video_processor.result_score

        result_placeholder.success(f"🌸 Dự đoán: **{label.upper()}**")
        score_placeholder.info(f"Độ chính xác: **{score:.1f}%**")
        progress_placeholder.progress(min(int(score), 100))
        time.sleep(0.3)   # refresh UI mỗi 0.3 giây


st.divider()

# ──────────────────────────────────────────────
# UPLOAD ẢNH (giữ nguyên từ code gốc)
# ──────────────────────────────────────────────

st.subheader("📁 Upload ảnh")
upload_file = st.file_uploader("Chọn một tấm ảnh hoa...", type=["jpg", "png", "jpeg"])

if upload_file is not None:
    image = Image.open(upload_file)
    st.image(image, caption="Ảnh bạn đã tải lên", width=300)

    with st.spinner("Đang phân tích..."):
        try:
            label, confidence = phanloai(image)
            st.success(f"Dự đoán: **{label.upper()}**")
            st.info(f"Độ chính xác: **{confidence:.2f}%**")
            st.progress(min(int(confidence), 100))
        except Exception as e:
            st.error(f"Có lỗi xảy ra: {e}")