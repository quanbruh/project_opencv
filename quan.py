import os 
import numpy as np 
import matplotlib.pyplot as plt 

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from keras.models import load_model
from keras import layers
import tensorflow as tf 
from keras.preprocessing.image import load_img, img_to_array
from keras.utils import image_dataset_from_directory
from keras.models import Sequential, load_model
from keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten

count = 0
dirs = os.listdir("images/")
for dir in dirs:
    files = list(os.listdir('images/' + dir))
    print(dir + ' Folder has ' + str(len(files)) + ' images')
    count = count + len(files)

print("image folder has " + str(count) + ' images')


base_dir = 'images/'
img_size = 180
batch = 32 

train_ds = tf.keras.utils.image_dataset_from_directory(base_dir,
                                                       seed = 123,
                                                       validation_split=0.2,
                                                       subset='training',
                                                       batch_size = batch,
                                                       image_size =(img_size, img_size)
                                                       )

val_ds = tf.keras.utils.image_dataset_from_directory(base_dir,
                                                       seed = 123,
                                                       validation_split=0.2,
                                                       subset='validation',
                                                       batch_size = batch,
                                                       image_size =(img_size, img_size)
                                                       )

flower_names = train_ds.class_names
print(flower_names)



i = 0
plt.figure(figsize=(10,10))

for images, labels in train_ds.take(1):
    for i in range(9):
        plt.subplot(3, 3, i+1)
        plt.imshow(images[i].numpy().astype('uint8'))
        plt.title(flower_names[labels[i]])
        plt.axis('off')
        


autotune =  tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size = autotune)
val_ds = val_ds.cache().prefetch(buffer_size = autotune)

data_augmentation = tf.keras.Sequential([
                                layers.Input(shape=(img_size, img_size, 3)),
                                layers.RandomFlip("horizontal"),
                                layers.RandomRotation(0.1),
                                layers.RandomZoom(0.1),
])

i = 0
plt.figure(figsize=(10,10))

for images, labels in train_ds.take(1):

    

    for i in range(9):
        images = data_augmentation(images)

        plt.subplot(3, 3, i+1)

        plt.imshow(images[0].numpy().astype('uint8'))

        plt.axis('off')


# tao model 
model = Sequential([
    data_augmentation,
    layers.Rescaling(1./255),
    Conv2D(16, 3, padding='same', activation='relu'),
    MaxPooling2D(),
    Conv2D(32, 3, padding='same', activation='relu'),
    MaxPooling2D(),
    Conv2D(64, 3, padding='same', activation='relu'),
    MaxPooling2D(),
    Dropout(0.2),
    Flatten(),
    Dense(128, activation="relu"),
    Dense(5)    
])

model.compile(
            optimizer='adam',
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy']
)

model.summary()
# history = model.fit(train_ds, epochs=15, validation_data=val_ds)

model = load_model("phanloaihoa.keras")




def phanloai(imagepath):
    input_image = tf.keras.utils.load_img(imagepath,
                                            target_size = (180, 180))
    input_image_array = tf.keras.utils.img_to_array(input_image)
    input_image_exp_dim = tf.expand_dims(input_image_array, 0)
    prediction = model.predict(input_image_exp_dim)
    result = tf.nn.softmax(prediction[0])
    flower_names[np.argmax(result)]
    output = 'the image is ' + flower_names[np.argmax(result)] + " with " + str(np.max(result)* 100)
    return output


print(phanloai('samples/test.jpg'))

print("Thứ tự class names:", train_ds.class_names)

print("training done")

model.save("mo_hinh_phanloai_hoa.keras")

