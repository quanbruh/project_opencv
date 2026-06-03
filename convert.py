import coremltools as ct
import tensorflow as tf
import numpy as np

# Load model của bạn
model = tf.keras.models.load_model("phanloaihoa.keras")

# Tên 5 class hoa — phải đúng thứ tự với lúc train
# Chạy lại code gốc của bạn để lấy flower_names chính xác
flower_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

# Convert sang Core ML
mlmodel = ct.convert(
    model,
    inputs=[ct.ImageType(
        name="image",
        shape=(1, 180, 180, 3),
        scale=1/255.0,     # model của bạn có Rescaling(1./255) — cần match
        bias=[0, 0, 0]
    )],
    classifier_config=ct.ClassifierConfig(flower_names),  # tự thêm label vào output
    minimum_deployment_target=ct.target.iOS16
)

mlmodel.short_description = "Phan loai hoa - 5 class"
mlmodel.save("PhanLoaiHoa.mlpackage")
print("Done! File saved: PhanLoaiHoa.mlpackage")