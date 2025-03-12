"""
Training script for waste classification models.
Supports multiple architectures and hyperparameter configurations.
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model_architecture import (
 WasteClassificationCNN,
 MobileNetTransferLearning,
 VGG16TransferLearning,
 compile_model,
 get_training_callbacks,
)


def create_data_generators(
 train_dir, val_dir, test_dir, img_size=(224, 224), batch_size=32
):
 """
 Create data generators with augmentation for training.

 Args:
 train_dir: Training data directory
 val_dir: Validation data directory
 test_dir: Test data directory
 img_size: Target image size
 batch_size: Batch size

 Returns:
 Tuple of (train_gen, val_gen, test_gen, class_names)
 """
 # Training data with augmentation
 train_datagen = ImageDataGenerator(
 rescale=1.0 / 255,
 rotation_range=20,
 width_shift_range=0.2,
 height_shift_range=0.2,
 horizontal_flip=True,
 zoom_range=0.2,
 shear_range=0.15,
 fill_mode="nearest",
 )

 # Validation and test without augmentation
 val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

 train_generator = train_datagen.flow_from_directory(
 train_dir,
 target_size=img_size,
 batch_size=batch_size,
 class_mode="sparse",
 shuffle=True,
 )

 val_generator = val_test_datagen.flow_from_directory(
 val_dir,
 target_size=img_size,
 batch_size=batch_size,
 class_mode="sparse",
 shuffle=False,
 )

 test_generator = val_test_datagen.flow_from_directory(
 test_dir,
 target_size=img_size,
 batch_size=batch_size,
 class_mode="sparse",
 shuffle=False,
 )

 class_names = list(train_generator.class_indices.keys())

 print(f"\nDataset loaded:")
 print(f" Training samples: {train_generator.samples}")
 print(f" Validation samples: {val_generator.samples}")
 print(f" Test samples: {test_generator.samples}")
 print(f" Number of classes: {len(class_names)}")
 print(f" Classes: {class_names}")

 return train_generator, val_generator, test_generator, class_names


def train_waste_classifier(
 data_dir,
 model_type="mobilenet",
 epochs=50,
 batch_size=32,
 learning_rate=0.001,
 optimizer="adam",
):
 """
 Train waste classification model.

 Args:
 data_dir: Root directory containing train/val/test folders
 model_type: 'cnn', 'mobilenet', or 'vgg16'
 epochs: Number of training epochs
 batch_size: Training batch size
 learning_rate: Initial learning rate
 optimizer: Optimizer type
 """
 # Create output directories
 os.makedirs("models", exist_ok=True)
 os.makedirs("logs/waste_classification", exist_ok=True)

 print("=" * 70)
 print("Waste Classification Training Pipeline")
 print("=" * 70)

 # Prepare data
 train_dir = os.path.join(data_dir, "train")
 val_dir = os.path.join(data_dir, "val")
 test_dir = os.path.join(data_dir, "test")

 train_gen, val_gen, test_gen, class_names = create_data_generators(
 train_dir, val_dir, test_dir, batch_size=batch_size
 )

 num_classes = len(class_names)

 # Build model
 print(f"\nBuilding {model_type} model...")

 if model_type == "cnn":
 model_builder = WasteClassificationCNN(num_classes=num_classes)
 elif model_type == "mobilenet":
 model_builder = MobileNetTransferLearning(num_classes=num_classes)
 elif model_type == "vgg16":
 model_builder = VGG16TransferLearning(num_classes=num_classes)
 else:
 raise ValueError(f"Unknown model type: {model_type}")

 model = model_builder.build_model()
 model = compile_model(model, learning_rate=learning_rate, optimizer_type=optimizer)

 print(model.summary())

 # Train model
 print("\n" + "=" * 70)
 print("Starting training...")
 print("=" * 70 + "\n")

 history = model.fit(
 train_gen,
 epochs=epochs,
 validation_data=val_gen,
 callbacks=get_training_callbacks(
 f"models/{model_type}_waste_classifier.h5", patience=10
 ),
 verbose=1,
 )

 # Evaluate on test set
 print("\n" + "=" * 70)
 print("Evaluating on test set...")
 print("=" * 70)

 test_results = model.evaluate(test_gen, verbose=1)
 print(f"\nTest Results:")
 print(f" Loss: {test_results[0]:.4f}")
 print(f" Accuracy: {test_results[1]:.4f}")
 print(f" Top-3 Accuracy: {test_results[2]:.4f}")

 # Save final model
 final_path = f"models/{model_type}_final.h5"
 model.save(final_path)
 print(f"\nFinal model saved to: {final_path}")

 # Save class names
 import json

 with open("models/class_names.json", "w") as f:
 json.dump(class_names, f)
 print("Class names saved to: models/class_names.json")

 return model, history, class_names


def experiment_learning_rates(
 data_dir, learning_rates=[0.0001, 0.001, 0.01], epochs=15, batch_size=32
):
 """
 Experiment with different learning rates.

 Args:
 data_dir: Data directory
 learning_rates: List of learning rates to test
 epochs: Epochs per experiment
 batch_size: Batch size
 """
 results = {}

 for lr in learning_rates:
 print(f"\n{'=' * 70}")
 print(f"Testing Learning Rate: {lr}")
 print("=" * 70)

 model, history, _ = train_waste_classifier(
 data_dir=data_dir,
 model_type="mobilenet",
 epochs=epochs,
 batch_size=batch_size,
 learning_rate=lr,
 )

 best_val_acc = max(history.history["val_accuracy"])
 results[lr] = best_val_acc

 print(f"\nLR {lr}: Best Val Accuracy = {best_val_acc:.4f}")

 print("\n" + "=" * 70)
 print("Learning Rate Experiment Results:")
 print("=" * 70)
 for lr, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
 print(f" LR {lr:8.5f}: {acc:.4f}")

 return results


if __name__ == "__main__":
 parser = argparse.ArgumentParser(description="Train waste classification model")
 parser.add_argument(
 "--data_dir",
 type=str,
 required=True,
 help="Root directory with train/val/test folders",
 )
 parser.add_argument(
 "--model",
 type=str,
 default="mobilenet",
 choices=["cnn", "mobilenet", "vgg16"],
 help="Model architecture",
 )
 parser.add_argument(
 "--epochs", type=int, default=50, help="Number of training epochs"
 )
 parser.add_argument(
 "--batch_size", type=int, default=32, help="Training batch size"
 )
 parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
 parser.add_argument(
 "--optimizer",
 type=str,
 default="adam",
 choices=["adam", "sgd", "sgd_momentum"],
 help="Optimizer type",
 )
 parser.add_argument(
 "--experiment_lr", action="store_true", help="Run learning rate experiment"
 )

 args = parser.parse_args()

 if args.experiment_lr:
 experiment_learning_rates(args.data_dir)
 else:
 train_waste_classifier(
 data_dir=args.data_dir,
 model_type=args.model,
 epochs=args.epochs,
 batch_size=args.batch_size,
 learning_rate=args.lr,
 optimizer=args.optimizer,
 )
