from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(rescale=1./255)
train_gen = datagen.flow_from_directory(
    "E:/MOUNIKA/INFRASTRUCTURE/split_data/train",
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

print(train_gen.class_indices)
