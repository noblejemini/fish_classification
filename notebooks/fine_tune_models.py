import os
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from data_preprocessing import train_generator, val_generator

# Directory with frozen-base best models
models_dir = "models"
fine_tuned_dir = "fine_tuned_models"
os.makedirs(fine_tuned_dir, exist_ok=True)

# Training params for fine-tuning
EPOCHS = 5
LEARNING_RATE = 1e-5
PATIENCE = 3
UNFREEZE_LAYERS = 50  # Number of layers from the end to unfreeze

# Track best model info
best_acc = 0.0
best_model_name = None

# Loop through each saved pre-trained model
for model_file in os.listdir(models_dir):
    if model_file.endswith("_best.h5"):
        model_path = os.path.join(models_dir, model_file)
        print(f"\n🔧 Fine-tuning {model_file}...")

        # Load model
        model = load_model(model_path)

        # Unfreeze last few layers for fine-tuning
        for layer in model.layers[-UNFREEZE_LAYERS:]:
            layer.trainable = True

        # Compile with lower learning rate
        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        # Callbacks for this model
        checkpoint_cb = ModelCheckpoint(
            os.path.join(fine_tuned_dir, f"{model_file.replace('_best', '_finetuned')}"),
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1
        )

        earlystop_cb = EarlyStopping(
            monitor="val_accuracy",
            patience=PATIENCE,
            restore_best_weights=True
        )

        # Fine-tune
        history = model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=EPOCHS,
            callbacks=[checkpoint_cb, earlystop_cb]
        )

        # Track best accuracy for comparison
        val_acc = max(history.history["val_accuracy"])
        print(f"✅ {model_file} fine-tuned best val_accuracy: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_name = os.path.join(fine_tuned_dir, f"{model_file.replace('_best', '_finetuned')}")

# Save the best fine-tuned model as "fish_best_model.h5"
if best_model_name:
    final_best_path = "fish_best_model.h5"
    os.rename(best_model_name, final_best_path)
    print(f"\n🏆 Best fine-tuned model saved as {final_best_path} with val_accuracy={best_acc:.4f}")
else:
    print("❌ No fine-tuned models found.")
