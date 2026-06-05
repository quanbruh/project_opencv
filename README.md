🌸 Flower Classification with AI  

📌 Giới thiệu  

Đây là project sử dụng Deep Learning để phân loại hoa theo hình ảnh.
Model được huấn luyện bằng TensorFlow/Keras và triển khai giao diện bằng Streamlit.  

Project có thể:

Upload ảnh để dự đoán  
Realtime camera classification  
Hiển thị xác suất dự đoán  

⚙️ Cài đặt
1. Clone repository  
git clone https://github.com/quanbruh/project_phanloai_hoa.git
cd flower-classifier
2. Tạo môi trường ảo  
python -m venv venv
3. Kích hoạt môi trường ảo  
venv\Scripts\activate
4. Cài thư viện  
pip install -r requirements.txt

Chạy ứng dụng  
streamlit run app.py

Link app : 
để chạy real time uncomment trong phần app 
# from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration


# class FlowerProcessor(VideoProcessorBase):
#     def __init__(self):
#         self.result_label = "Đang chờ..."
#         self.result_score = 0.0
#         self._lock = threading.Lock()
#         self._frame_count = 0

#     def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
#         img = frame.to_image()          # PIL Image (RGB)

#         # Chỉ predict mỗi 10 frame để không lag
#         self._frame_count += 1
#         if self._frame_count % 10 == 0:
#             label, score = phanloai(img)
#             with self._lock:
#                 self.result_label = label
#                 self.result_score = score

#         return frame                    # trả frame gốc (không vẽ lên)


# st.subheader("Real-time (camera)")

# RTC_CONFIG = RTCConfiguration({
#     "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
# })

# ctx = webrtc_streamer(
#     key="flower-realtime",
#     video_processor_factory=FlowerProcessor,
#     rtc_configuration=RTC_CONFIG,
#     media_stream_constraints={"video": True, "audio": False},
#     async_processing=True,
# )

# # Hiện kết quả real-time bên dưới video
# if ctx.video_processor:
#     result_placeholder = st.empty()
#     score_placeholder   = st.empty()
#     progress_placeholder = st.empty()

#     import time
#     while ctx.state.playing:
#         with ctx.video_processor._lock:
#             label = ctx.video_processor.result_label
#             score = ctx.video_processor.result_score

#         result_placeholder.success(f"🌸 Dự đoán: **{label.upper()}**")
#         score_placeholder.info(f"Độ chính xác: **{score:.1f}%**")
#         progress_placeholder.progress(min(int(score), 100))
#         time.sleep(0.3)   # refresh UI mỗi 0.3 giây


# st.divider()