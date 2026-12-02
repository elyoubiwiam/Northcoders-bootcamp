from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam


def build_model(num_classes, hidden_units=(16, 16), activation="relu", learning_rate=0.001):
    model = Sequential()
    model.add(Input(shape=(64,)))

    for units in hidden_units:
        model.add(Dense(units, activation=activation))

    model.add(Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model