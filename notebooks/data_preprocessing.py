from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Folder paths (adjust as needed)
train_dir = './data/images/train'
val_dir = './data/images/val'
test_dir = './data/images/test'

# Image parameters
img_height, img_width = 224, 224
batch_size = 32

# Data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Only rescaling for validation and test
val_test_datagen = ImageDataGenerator(rescale=1./255)

# Training generator
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    color_mode='rgb',
    shuffle=True
)

# Validation generator
val_generator = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    color_mode='rgb',
    shuffle=False
)

# Test generator (optional)
test_generator = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    color_mode='rgb',
    shuffle=False
)
num_classes = len(train_generator.class_indices)


# Summary
print(f"Number of training images: {train_generator.samples}")
print(f"Number of validation images: {val_generator.samples}")
print(f"Number of test images: {test_generator.samples}")
print(f"Number of classes: {train_generator.num_classes}")
print("Class indices:", train_generator.class_indices)


