import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

val_dir = "E:\MOUNIKA\INFRASTRUCTURE\data\split\valid"
model_path = "E:\MOUNIKA\INFRASTRUCTURE\models"

model = load_model(model_path)

datagen = ImageDataGenerator(rescale=1./255)
val_gen = datagen.flow_from_directory(
    val_dir, target_size=(224,224), batch_size=32, class_mode="binary", shuffle=False
)

y_pred = model.predict(val_gen)
y_pred = (y_pred > 0.5).astype(int)
y_true = val_gen.classes

print(classification_report(y_true, y_pred, target_names=val_gen.class_indices.keys()))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=val_gen.class_indices.keys(),
            yticklabels=val_gen.class_indices.keys())
plt.title("Confusion Matrix")
plt.show()
