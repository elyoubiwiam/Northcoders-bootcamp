import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

from data import generate_image_dataset
from display import image_to_text, LABEL_NAMES

X, y = generate_image_dataset(samples_per_class=100)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Sequential([
    Input(shape=(64,)),
    Dense(16, activation="relu"),
    Dense(16, activation="relu"),
    Dense(3, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(X_train, y_train, epochs=15)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test accuracy: {accuracy:.2%}")

predictions = model.predict(X_test)
predicted_labels = np.argmax(predictions, axis=1)

wrong = np.sum(predicted_labels != y_test)
print(f"Wrong predictions: {wrong} out of {len(y_test)}")

for i in range(6):
    print(image_to_text(X_test[i]))
    print("True label:", LABEL_NAMES[y_test[i]])
    print("Predicted label:", LABEL_NAMES[predicted_labels[i]])
    print()


