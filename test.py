import os
import numpy as np
import tensorflow as tf
from keras.models import load_model
import streamlit as st
from PIL import Image


# import av
from streamlit_webrtc import webrtc_streamer

st.set_page_config(page_title="Flower Classifier", page_icon="🌸")
st.header("Phân loại hoa cùng AI 🌸")

# 1. Cache mô hình để không phải load lại nhiều lần
@st.cache_resource
def load_my_model():
    return load_model("phanloaihoa.keras")

model = load_my_model()

# 2. Danh sách tên hoa (Nên khai báo cố định để nhanh hơn, 
# hoặc giữ cách load từ directory nếu thư mục images luôn có sẵn)
flower_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips'] 

def phanloai(img_object):
    # Resize và xử lý ảnh trực tiếp từ đối tượng UploadedFile
    img = img_object.resize((180, 180))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)
    
    prediction = model.predict(img_array)
    result = tf.nn.softmax(prediction[0])
    
    class_name = flower_names[np.argmax(result)]
    score = np.max(result) * 100
    
    return class_name, score



camera = st.camera_input("Chụp ảnh hoa")

if camera is not None:

    image = Image.open(camera)

    st.image(image, caption='Ảnh vừa chụp', width=300)

    label, confidence = phanloai(image)

    st.success(f"Dự đoán: {label}")

    st.info(f"Độ chính xác: {confidence:.2f}%")




# 3. Giao diện người dùng
upload_file = st.file_uploader("Chọn một tấm ảnh hoa...", type=["jpg", "png", "jpeg"])

if upload_file is not None:
    # Hiển thị ảnh đã chọn
    image = Image.open(upload_file)
    st.image(image, caption='Ảnh bạn đã tải lên', width=300)
    
    with st.spinner('Đang phân tích...'):
        try:
            label, confidence = phanloai(image)
            
            # Hiển thị kết quả chuyên nghiệp hơn
            st.success(f"Dự đoán: **{label.upper()}**")
            st.info(f"Độ chính xác : **{confidence:.2f}%**")
            
            # Hiển thị thanh tiến trình độ tin cậy
            st.progress(int(confidence))
            
        except Exception as e:
            st.error(f"Có lỗi xảy ra: {e}")




# st.header("Realtime Camera 🌸")

# def process(frame):

#     img = frame.to_ndarray(format="bgr24")

#     rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#     image = Image.fromarray(rgb)

#     label, confidence = phanloai(image)

#     text = f"{label} ({confidence:.1f}%)"

#     cv2.putText(
#         img,
#         text,
#         (30, 50),
#         cv2.FONT_HERSHEY_SIMPLEX,
#         1,
#         (0, 255, 0),
#         2
#     )

#     return av.VideoFrame.from_ndarray(img, format="bgr24")


# webrtc_streamer(
#     key="flower-realtime",
#     video_frame_callback=process,
#     media_stream_constraints={"video": True, "audio": False}
# )