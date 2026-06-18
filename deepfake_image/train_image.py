import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR,"data")

MODEL_DIR = os.path.join(BASE_DIR,"model")

os.makedirs(MODEL_DIR,exist_ok=True)


datagen = ImageDataGenerator(
    rescale=1/255,
    validation_split=0.2
)


train_data = datagen.flow_from_directory(
    DATA_PATH,
    target_size=(128,128),
    batch_size=16,
    class_mode="binary",
    subset="training"
)


test_data = datagen.flow_from_directory(
    DATA_PATH,
    target_size=(128,128),
    batch_size=16,
    class_mode="binary",
    subset="validation"
)


print(train_data.class_indices)


model = Sequential([
    
    Conv2D(
        32,
        (3,3),
        activation="relu",
        input_shape=(128,128,3)
    ),

    MaxPooling2D(2,2),

    Conv2D(
        64,
        (3,3),
        activation="relu"
    ),

    MaxPooling2D(2,2),

    Flatten(),

    Dense(
        64,
        activation="relu"
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])


model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


model.fit(
    train_data,
    validation_data=test_data,
    epochs=10
)


model.save(
    os.path.join(
        MODEL_DIR,
        "deepfake_image_model.h5"
    )
)


print("MODEL SAVED SUCCESSFULLY")