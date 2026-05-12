import numpy as np
import tensorflow as tf
from keras.models import load_model
import streamlit as st
from PIL import Image
import cv2
import time

st.set_page_config(page_title="Flower Classifier Real-Time", page_icon="🌸", layout="wide")
st.title("🌸 Phân loại hoa Real-Time")
st.caption("OpenCV đọc webcam liên tục — dự đoán mỗi 0.3 giây")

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

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Cài đặt")
    INTERVAL  = st.slider("Khoảng cách dự đoán (giây)", 0.1, 2.0, 0.3, 0.1)
    CAM_INDEX = st.number_input("Camera index (0 = mặc định)", 0, 5, 0, 1)
    run       = st.toggle("▶️ Bật Real-Time", value=False)

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ── Layout ────────────────────────────────────────────────────────────────────
col_cam, col_result = st.columns([1, 1], gap="large")

with col_cam:
    st.subheader("📷 Camera")
    frame_placeholder = st.empty()

with col_result:
    st.subheader("🔍 Kết quả dự đoán")
    result_placeholder  = st.empty()
    chart_placeholder   = st.empty()
    history_placeholder = st.empty()

# ── Vòng lặp real-time dùng OpenCV ───────────────────────────────────────────
if run:
    cap = cv2.VideoCapture(int(CAM_INDEX))

    if not cap.isOpened():
        st.error("❌ Không mở được camera! Kiểm tra lại Camera index.")
        st.stop()

    last_predict_time = 0

    try:
        while run:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Không đọc được frame từ camera.")
                break

            # OpenCV BGR → RGB → PIL
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img   = Image.fromarray(frame_rgb)

            # Hiển thị frame liên tục
            frame_placeholder.image(pil_img, channels="RGB", use_container_width=True)

            # Dự đoán theo interval
            now = time.time()
            if now - last_predict_time >= INTERVAL:
                last_predict_time = now
                label, score, all_scores = phanloai(pil_img)
                emoji    = flower_emoji.get(label, "🌸")
                time_str = time.strftime("%H:%M:%S")

                # Lưu lịch sử
                st.session_state.history.append((time_str, label, score))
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

            # Nhỏ sleep để không chiếm 100% CPU
            time.sleep(0.03)

    finally:
        cap.release()

else:
    frame_placeholder.info("👈 Bật toggle **▶️ Bật Real-Time** ở sidebar để bắt đầu.")
    with result_placeholder.container():
        st.info("Đang chờ...")