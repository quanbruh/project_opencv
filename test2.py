import numpy as np
import tensorflow as tf
from keras.models import load_model
import streamlit as st
from PIL import Image
import av
import time
import threading
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

st.set_page_config(page_title="Flower Classifier Real-Time", page_icon="🌸", layout="wide")
st.title("🌸 Phân loại hoa Real-Time")
st.caption("Stream từ trình duyệt — dự đoán mỗi 0.3 giây")

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_my_model():
    return load_model("phanloaihoa.keras")

model = load_my_model()

flower_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
flower_emoji = {
    'daisy':      '🌼',
    'dandelion':  '🌿',
    'roses':      '🌹',
    'sunflowers': '🌻',
    'tulips':     '🌷',
}

# ── Hàm dự đoán ───────────────────────────────────────────────────────────────
def phanloai(img: Image.Image):
    img_resized = img.convert("RGB").resize((180, 180))
    img_array   = tf.keras.utils.img_to_array(img_resized)
    img_array   = tf.expand_dims(img_array, 0)
    prediction  = model.predict(img_array, verbose=0)
    result      = tf.nn.softmax(prediction[0])
    class_name  = flower_names[np.argmax(result)]
    score       = float(np.max(result)) * 100
    return class_name, score, result.numpy()

# ── Video Processor: nhận frame từ browser, predict theo interval ─────────────
class FlowerProcessor(VideoProcessorBase):
    def __init__(self):
        self.interval       = 0.3
        self.last_time      = 0.0
        self.lock           = threading.Lock()
        # Kết quả mới nhất — đọc từ main thread
        self.label          = None
        self.score          = None
        self.all_scores     = None
        self.last_frame_pil = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_image()  # PIL Image

        now = time.time()
        if now - self.last_time >= self.interval:
            self.last_time = now
            label, score, all_scores = phanloai(img)
            with self.lock:
                self.label      = label
                self.score      = score
                self.all_scores = all_scores
                self.last_frame_pil = img

        return frame  # trả về frame gốc để hiển thị trong webrtc

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── Layout ────────────────────────────────────────────────────────────────────
col_cam, col_result = st.columns([1, 1], gap="large")

with col_cam:
    st.subheader("📷 Camera")
    INTERVAL = st.slider("Khoảng cách dự đoán (giây)", 0.1, 2.0, 0.3, 0.1)

    ctx = webrtc_streamer(
        key="flower-realtime",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=FlowerProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    # Cập nhật interval khi slider thay đổi
    if ctx.video_processor:
        ctx.video_processor.interval = INTERVAL

with col_result:
    st.subheader("🔍 Kết quả dự đoán")
    result_placeholder  = st.empty()
    chart_placeholder   = st.empty()
    history_placeholder = st.empty()

# ── Polling loop: đọc kết quả từ processor và cập nhật UI ────────────────────
if ctx.state.playing and ctx.video_processor:
    while True:
        processor = ctx.video_processor

        with processor.lock:
            label      = processor.label
            score      = processor.score
            all_scores = processor.all_scores

        if label is not None:
            emoji    = flower_emoji.get(label, "🌸")
            time_str = time.strftime("%H:%M:%S")

            # Lưu lịch sử
            if (not st.session_state.history or
                    st.session_state.history[-1][1] != label or
                    time.time() - getattr(st.session_state, "_last_save", 0) >= INTERVAL):
                st.session_state.history.append((time_str, label, score))
                st.session_state._last_save = time.time()
                if len(st.session_state.history) > 10:
                    st.session_state.history.pop(0)

            # Kết quả chính
            with result_placeholder.container():
                st.metric(
                    label="Loài hoa",
                    value=f"{emoji} {label.upper()}",
                    delta=f"{score:.1f}% độ chính xác",
                )
                st.progress(int(score), text=f"{score:.2f}%")

            # Xác suất từng loài
            with chart_placeholder.container():
                st.markdown("**Xác suất từng loài:**")
                for name, s in zip(flower_names, all_scores):
                    em = flower_emoji.get(name, "🌸")
                    st.progress(float(s), text=f"{em} {name}: {s*100:.1f}%")

            # Lịch sử
            with history_placeholder.container():
                st.markdown("**📋 Lịch sử 10 lần gần nhất:**")
                for t, l, sc in reversed(st.session_state.history):
                    em = flower_emoji.get(l, "🌸")
                    st.text(f"[{t}]  {em} {l:<12}  {sc:.1f}%")

        time.sleep(INTERVAL)

else:
    with result_placeholder.container():
        st.info("▶️ Bấm **START** trên camera để bắt đầu dự đoán real-time.")