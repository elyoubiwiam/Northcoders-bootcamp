import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import set_random_seed

from data import generate_image_dataset
from display import image_to_text, LABEL_NAMES
from model import build_model

set_random_seed(42)

X, y = generate_image_dataset(samples_per_class=100)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_classes = len(LABEL_NAMES)

baseline = {
    "hidden_units": (16, 16),
    "activation": "relu",
    "learning_rate": 0.001,
    "epochs": 15,
}

experiments = {
    "baseline": {},
    "more neurons": {"hidden_units": (64, 64)},
    "one hidden layer": {"hidden_units": (16,)},
    "tanh activation": {"activation": "tanh"},
    "higher learning rate": {"learning_rate": 0.01},
    "more epochs": {"epochs": 30},
}

for name, changes in experiments.items():
    settings = {**baseline, **changes}

    model = build_model(
        num_classes,
        hidden_units=settings["hidden_units"],
        activation=settings["activation"],
        learning_rate=settings["learning_rate"],
    )
    model.fit(X_train, y_train, epochs=settings["epochs"], verbose=0)

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"{name}: accuracy {accuracy:.2%}, loss {loss:.4f}")

final_model = build_model(num_classes, hidden_units=(64, 64))
final_model.fit(X_train, y_train, epochs=30, verbose=0)

predictions = final_model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

wrong = np.sum(predicted_labels != y_test)
print(f"Final model wrong predictions: {wrong} out of {len(y_test)}")

for i in range(8):
    print(image_to_text(X_test[i]))
    print("True label:", LABEL_NAMES[y_test[i]])
    print("Predicted label:", LABEL_NAMES[predicted_labels[i]])
    print()