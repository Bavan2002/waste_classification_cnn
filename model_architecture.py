"""
CNN architectures for waste classification.
Implements custom CNN and transfer learning with MobileNetV2.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, VGG16


class WasteClassificationCNN:
 """
 Custom CNN architecture for multi-class waste classification.
 Progressive feature extraction with 4 convolutional blocks.
 """

 def __init__(self, num_classes=9, input_shape=(224, 224, 3)):
 self.num_classes = num_classes
 self.input_shape = input_shape

 def build_model(self):
 """Build custom CNN with progressive dropout."""
 model = models.Sequential(
 [
 layers.Input(shape=self.input_shape),
 # Block 1: Initial feature extraction
 layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
 layers.BatchNormalization(),
 layers.MaxPooling2D((2, 2)),
 layers.Dropout(0.25),
 # Block 2: Intermediate features
 layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
 layers.BatchNormalization(),
 layers.MaxPooling2D((2, 2)),
 layers.Dropout(0.25),
 # Block 3: Complex features
 layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
 layers.BatchNormalization(),
 layers.MaxPooling2D((2, 2)),
 layers.Dropout(0.3),
 # Block 4: High-level features
 layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
 layers.BatchNormalization(),
 layers.MaxPooling2D((2, 2)),
 layers.Dropout(0.3),
 # Classification head
 layers.Flatten(),
 layers.Dense(256, activation="relu"),
 layers.BatchNormalization(),
 layers.Dropout(0.5),
 layers.Dense(self.num_classes, activation="softmax"),
 ]
 )

 return model


class MobileNetTransferLearning:
 """
 Transfer learning using MobileNetV2 for efficient waste classification.
 Optimized for deployment with fewer parameters.
 """

 def __init__(self, num_classes=9, input_shape=(224, 224, 3), trainable_layers=50):
 self.num_classes = num_classes
 self.input_shape = input_shape
 self.trainable_layers = trainable_layers

 def build_model(self):
 """Build MobileNetV2-based transfer learning model."""
 # Load pretrained base
 base_model = MobileNetV2(
 input_shape=self.input_shape,
 include_top=False,
 weights="imagenet",
 pooling="avg",
 )

 # Fine-tune last layers
 base_model.trainable = True
 for layer in base_model.layers[: -self.trainable_layers]:
 layer.trainable = False

 # Build complete model
 inputs = keras.Input(shape=self.input_shape)

 # Preprocessing
 x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

 # Base model
 x = base_model(x, training=False)

 # Custom head
 x = layers.Dropout(0.4)(x)
 x = layers.Dense(128, activation="relu")(x)
 x = layers.Dropout(0.3)(x)
 outputs = layers.Dense(self.num_classes, activation="softmax")(x)

 model = keras.Model(inputs, outputs)
 return model


class VGG16TransferLearning:
 """
 VGG16-based transfer learning (baseline comparison).
 Higher parameter count but proven architecture.
 """

 def __init__(self, num_classes=9, input_shape=(224, 224, 3)):
 self.num_classes = num_classes
 self.input_shape = input_shape

 def build_model(self):
 """Build VGG16-based model."""
 base_model = VGG16(
 input_shape=self.input_shape, include_top=False, weights="imagenet"
 )

 # Freeze base layers
 base_model.trainable = False

 # Build model
 inputs = keras.Input(shape=self.input_shape)
 x = tf.keras.applications.vgg16.preprocess_input(inputs)
 x = base_model(x, training=False)
 x = layers.GlobalAveragePooling2D()(x)
 x = layers.Dense(256, activation="relu")(x)
 x = layers.Dropout(0.5)(x)
 outputs = layers.Dense(self.num_classes, activation="softmax")(x)

 model = keras.Model(inputs, outputs)
 return model


def compile_model(model, learning_rate=0.001, optimizer_type="adam"):
 """
 Compile model with specified optimizer and metrics.

 Args:
 model: Keras model instance
 learning_rate: Learning rate for optimizer
 optimizer_type: 'adam', 'sgd', or 'sgd_momentum'
 """
 # Select optimizer
 if optimizer_type == "adam":
 optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
 elif optimizer_type == "sgd":
 optimizer = keras.optimizers.SGD(learning_rate=learning_rate)
 elif optimizer_type == "sgd_momentum":
 optimizer = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
 else:
 raise ValueError(f"Unknown optimizer: {optimizer_type}")

 model.compile(
 optimizer=optimizer,
 loss="sparse_categorical_crossentropy",
 metrics=[
 "accuracy",
 keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
 ],
 )

 return model


def get_training_callbacks(
 model_save_path="models/best_waste_classifier.h5", patience=10
):
 """
 Configure callbacks for training optimization.

 Args:
 model_save_path: Where to save best model
 patience: Patience for early stopping
 """
 callbacks = [
 keras.callbacks.ModelCheckpoint(
 model_save_path,
 monitor="val_accuracy",
 save_best_only=True,
 mode="max",
 verbose=1,
 ),
 keras.callbacks.ReduceLROnPlateau(
 monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1
 ),
 keras.callbacks.EarlyStopping(
 monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
 ),
 keras.callbacks.TensorBoard(
 log_dir="logs/waste_classification", histogram_freq=1
 ),
 ]

 return callbacks
