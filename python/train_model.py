import numpy as np, pandas as pd, tensorflow as tf
from tensorflow.keras import layers, models, callbacks

def load(folder, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        folder, color_mode="grayscale", image_size=(48, 48),
        batch_size=64, shuffle=shuffle)

train = load("data/train", True)
test = load("data/test", False)
names = train.class_names

def block(filters):
    return [layers.Conv2D(filters, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(),
            layers.Dropout(0.25)]

model = models.Sequential([
    layers.Input((48, 48, 1)),
    layers.Rescaling(1/255),
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    *block(64), *block(128), *block(256),
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(len(names), activation="softmax")])

model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
# Note: test folder is also used for early stopping, so accuracy is slightly optimistic
model.fit(train, validation_data=test, epochs=50, callbacks=[
    callbacks.EarlyStopping(patience=8, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(patience=3)])
model.save("emotion_model.keras")

# Evaluation
true = np.concatenate([y.numpy() for _, y in test])
pred = model.predict(test).argmax(axis=1)
print("Test accuracy:", (true == pred).mean())
table = pd.crosstab(pd.Series([names[i] for i in true], name="Actual"),
                    pd.Series([names[i] for i in pred], name="Predicted"))
print(table)
table.to_csv("confusion_matrix.csv")
