# evaluate_models.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.models import load_model
from data_preprocessing import test_generator, train_generator, val_generator  # Import generators

# Folder where best models are saved
models_dir = "models"
model_files = [f for f in os.listdir(models_dir) if f.endswith("_best.h5")]

results = []

for model_file in model_files:
    print(f"\n Evaluating {model_file}...")
    model_path = os.path.join(models_dir, model_file)
    model = load_model(model_path)

    # Evaluate on test data
    loss, accuracy = model.evaluate(test_generator, verbose=0)
    
    # Predictions
    y_pred_probs = model.predict(test_generator, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_generator.classes
    class_labels = list(test_generator.class_indices.keys())

    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True)

    results.append({
        "Model": model_file.replace("_best.h5", ""),
        "Accuracy": accuracy,
        "Precision": report["weighted avg"]["precision"],
        "Recall": report["weighted avg"]["recall"],
        "F1-score": report["weighted avg"]["f1-score"]
    })

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title(f"Confusion Matrix - {model_file}")
    plt.show()

# Save results as DataFrame
df_results = pd.DataFrame(results)
print("\n📊 Model Comparison:")
print(df_results)

# Plot metrics comparison
df_results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]].plot(kind="bar", figsize=(10,6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.show()
