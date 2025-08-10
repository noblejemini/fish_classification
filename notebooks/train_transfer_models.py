import os
import tensorflow as tf
from tensorflow.keras.applications import VGG16, ResNet50, MobileNet, InceptionV3, MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from data_preprocessing import train_generator, val_generator, test_generator, num_classes

# Directory to save models
os.makedirs('models', exist_ok=True)

# List of pre-trained models
pretrained_models = {
    'VGG16': VGG16,
    'ResNet50': ResNet50,
    'MobileNet': MobileNet,
    'InceptionV3': InceptionV3,
    'MobileNetV2': MobileNetV2
}

# Training parameters
EPOCHS = 10
BATCH_SIZE = 32
PATIENCE = 3

for model_name, model_fn in pretrained_models.items():
    print(f"\n🔧 Training {model_name}...")

    base_model = model_fn(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False  # freeze base

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    checkpoint_cb = ModelCheckpoint(
        f'models/{model_name}_best.h5',
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        verbose=1
    )

    earlystop_cb = EarlyStopping(
        monitor='val_accuracy',
        patience=PATIENCE,
        restore_best_weights=True
    )

    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=[checkpoint_cb, earlystop_cb]
    )

    print(f"✅ Finished training {model_name}. Best model saved as models/{model_name}_best.h5")
