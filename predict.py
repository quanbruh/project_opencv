import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import tensorflow as tf

# ==========================================
# 1. CONFIG
# ==========================================

MODEL_PATH = "mo_hinh_phanloai_hoa.keras"

IMG_SIZE = (180, 180)

flower_names = [
    "daisy",
    "dandelion",
    "rose",
    "sunflower",
    "tulip"
]

# ==========================================
# 2. LOAD MODEL
# ==========================================

print("Loading model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")

# ==========================================
# 3. PREPROCESS IMAGE
# ==========================================

def preprocess_image(image):

    # Nếu đầu vào là đường dẫn ảnh
    if isinstance(image, str):

        image = cv2.imread(image)

        if image is None:
            raise ValueError("Khong the doc anh!")

    # Chuyển BGR sang RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize ảnh
    image = cv2.resize(image, IMG_SIZE)

    # Thêm batch dimension
    image = np.expand_dims(image, axis=0)

    # Không chia 255 vì model có Rescaling bên trong
    return image


# ==========================================
# 4. PREDICT FLOWER
# ==========================================

def predict_flower(image):

    input_data = preprocess_image(image)

    # Model trả về logits vì lớp cuối dùng Linear
    logits = model.predict(input_data, verbose=0)[0]

    # Chuyển logits thành xác suất
    probabilities = tf.nn.softmax(logits).numpy()

    # Lấy class có xác suất cao nhất
    predicted_index = np.argmax(probabilities)

    flower_name = flower_names[predicted_index]

    confidence = probabilities[predicted_index] * 100

    return flower_name, confidence, probabilities


# ==========================================
# 5. PREDICT FROM IMAGE
# ==========================================

def predict_from_image(image_path):

    if not os.path.exists(image_path):
        print("Khong tim thay anh!")
        return

    try:
        flower, confidence, probabilities = predict_flower(image_path)

        print("\n========== RESULT ==========")

        print("Flower:", flower)

        print(f"Confidence: {confidence:.2f}%")

        print("\nAll predictions:")

        for i, name in enumerate(flower_names):
            print(f"{name}: {probabilities[i] * 100:.2f}%")

        print("============================")

    except Exception as e:
        print("Prediction error:", e)


# ==========================================
# 6. PREDICT FROM CAMERA
# ==========================================

def predict_from_camera(camera_id=0):

    cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("Khong the mo camera!")
        return

    print("\nCamera started!")
    print("Press Q to exit.")

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Khong the doc frame!")
            break

        try:
            flower, confidence, probabilities = predict_flower(frame)

            # Hiển thị kết quả
            text = f"{flower}: {confidence:.2f}%"

            cv2.putText(
                frame,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        except Exception as e:
            print("Prediction error:", e)

        cv2.imshow("Flower Classification", frame)

        # Nhấn Q để thoát
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==========================================
# 7. MAIN
# ==========================================

if __name__ == "__main__":

    # image_path = ("test.jpg")
    # predict_from_image(image_path)
    predict_from_camera(1)
