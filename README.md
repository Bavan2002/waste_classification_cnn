# Waste Classification CNN

Deep learning system for automated waste classification using Convolutional Neural Networks. Helps improve recycling efficiency and waste management.

## Overview

This project implements a multi-class image classification system to categorize waste materials into 9 different categories. The system uses deep learning with multiple architecture options and provides disposal recommendations through a web interface.

## Features

- **Multiple CNN Architectures**: Custom CNN, MobileNetV2, VGG16
- **9 Waste Categories**: Cardboard, Glass, Metal, Paper, Plastic, Food Organics, Vegetation, Textiles, Miscellaneous
- **Transfer Learning**: Pretrained models for better accuracy
- **Data Augmentation**: Robust training with image transformations 
- **Web Application**: Flask-based interface for easy testing
- **Disposal Recommendations**: Automated suggestions for proper waste disposal
- **Experiment Tools**: Learning rate and optimizer comparison utilities

## Technical Stack

- **Framework**: TensorFlow / Keras
- **Web**: Flask
- **Image Processing**: PIL, NumPy
- **Visualization**: Matplotlib (for analysis)
- **Python**: 3.8+

## Project Structure

```
waste_classification_cnn/
├── model_architecture.py # CNN architectures (Custom, MobileNetV2, VGG16)
├── train.py # Training script with experiments
├── app.py # Flask web application
├── requirements.txt # Python dependencies
├── README.md # Documentation
├── data/
│ ├── train/ # Training images by class
│ ├── val/ # Validation images
│ └── test/ # Test images
├── models/ # Saved models
│ ├── mobilenet_waste_classifier.h5
│ └── class_names.json
├── logs/ # Training logs
└── templates/ # HTML templates for Flask
 └── index.html
```

## Installation

```bash
# Navigate to project
cd waste_classification_cnn

# Create virtual environment
python -m venv venv
source venv/bin/activate # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset

**RealWaste Dataset** from UCI Machine Learning Repository
- **Total Images**: 4,752 (224×224 pixels)
- **Classes**: 9 waste categories
- **Split**: 70% train / 15% val / 15% test
- **Download**: [UCI RealWaste Dataset](https://archive.ics.uci.edu/dataset/908/realwaste)

### Dataset Structure

Organize your data as:
```
data/
├── train/
│ ├── Cardboard/
│ ├── Glass/
│ ├── Metal/
│ ├── Paper/
│ ├── Plastic/
│ ├── Food_Organics/
│ ├── Vegetation/
│ ├── Textile_Trash/
│ └── Miscellaneous_Trash/
├── val/ (same structure)
└── test/ (same structure)
```

## Usage

### 1. Train Model

**Train with MobileNetV2 (recommended)**:
```bash
python train.py --data_dir data --model mobilenet --epochs 50 --batch_size 32 --lr 0.001
```

**Train custom CNN**:
```bash
python train.py --data_dir data --model cnn --epochs 50
```

**Train with VGG16**:
```bash
python train.py --data_dir data --model vgg16 --epochs 40
```

**Arguments**:
- `--data_dir`: Data root directory (required)
- `--model`: Model type - cnn, mobilenet, vgg16 (default: mobilenet)
- `--epochs`: Training epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--optimizer`: adam, sgd, or sgd_momentum (default: adam)

### 2. Run Experiments

**Learning rate experiment**:
```bash
python train.py --data_dir data --experiment_lr
```

Tests multiple learning rates (0.0001, 0.001, 0.01) and reports results.

### 3. Launch Web Application

```bash
python app.py
```

Access at `http://localhost:5000`

Upload waste images to get:
- Classification result
- Confidence score
- Disposal bin recommendation
- Recycling tips

## Model Architectures

### Custom CNN
- 4 convolutional blocks (32→64→128→256 filters)
- Progressive dropout (0.25→0.5)
- Batch normalization
- ~13.4M parameters
- Test accuracy: ~71%

### MobileNetV2 (Recommended)
- Transfer learning from ImageNet
- Fine-tuned last 50 layers
- Lightweight and efficient
- ~2.6M parameters
- Test accuracy: ~77%

### VGG16 (Baseline)
- Classic architecture
- Frozen base layers
- Custom classification head
- ~14.9M parameters
- Test accuracy: ~68%

## Performance

| Model | Accuracy | Parameters | Speed | Use Case |
|-------|----------|------------|-------|----------|
| MobileNetV2 | 76-77% | 2.6M | Fast | Production |
| Custom CNN | 71-73% | 13.4M | Medium | Research |
| VGG16 | 68-69% | 14.9M | Slow | Baseline |

## Training Features

**Callbacks**:
- ModelCheckpoint: Save best model
- ReduceLROnPlateau: Adaptive learning rate
- EarlyStopping: Prevent overfitting
- TensorBoard: Training visualization

**Data Augmentation**:
- Rotation (±20°)
- Width/height shift (20%)
- Horizontal flip
- Zoom (±20%)
- Shear transformation

## Waste Categories

| Category | Disposal | Icon | Recycling Tips |
|----------|----------|------|----------------|
| Cardboard | Recycling | | Flatten boxes, keep dry |
| Glass | Recycling | | Rinse, remove caps |
| Metal | Recycling | | Rinse cans, crush |
| Paper | Recycling | | Keep clean and dry |
| Plastic | Recycling | | Check recycling number |
| Food Organics | Compost | | Avoid meat/dairy |
| Vegetation | Green Waste | | Garden waste only |
| Textiles | Donation | | Donate if usable |
| Misc Trash | Landfill | | General waste |

## API Endpoints

### POST /predict
Upload image for classification

**Request**:
```bash
curl -X POST -F "file=@waste_image.jpg" http://localhost:5000/predict
```

**Response**:
```json
{
 "class": "Plastic",
 "confidence": 0.89,
 "confidence_percent": 89.0,
 "disposal_bin": "Recycling Bin",
 "icon": "",
 "color": "#FF6B6B",
 "tips": "Check recycling number, rinse containers",
 "all_predictions": [...]
}
```

### GET /info
Get disposal information for all classes

## Experimental Results

### Learning Rate Analysis
| LR | Best Val Acc | Status |
|----|--------------|--------|
| 0.0001 | 34.52% | Too slow |
| **0.001** | **64.06%** | ✓ Optimal |
| 0.01 | 44.18% | Unstable |

### Optimizer Comparison
| Optimizer | Test Acc | Notes |
|-----------|----------|-------|
| SGD | 11.79% | Failed (no momentum) |
| SGD+Momentum | 51.42% | Better |
| **Adam** | **73.30%** | ✓ Best |

**Key Insight**: Momentum is critical for SGD in non-convex optimization. Adam provides superior adaptive learning rates.

## Customization

### Add New Waste Category

1. Add category folder to dataset
2. Update `DISPOSAL_INFO` in `app.py`
3. Retrain model

### Modify Architecture

Edit `model_architecture.py`:
```python
# Change filter progression
layers.Conv2D(64, (3, 3), activation='relu')

# Adjust dropout
layers.Dropout(0.4)

# Change dense layers
layers.Dense(512, activation='relu')
```

### Change Image Size

Update both training and app:
```python
img_size = (256, 256) # Instead of (224, 224)
```

## Troubleshooting

**Low accuracy**:
- Ensure balanced dataset
- Increase training epochs
- Try transfer learning (MobileNetV2)
- Verify data augmentation

**Overfitting**:
- Increase dropout rates
- Add more data augmentation
- Use early stopping
- Collect more training data

**Out of memory**:
- Reduce batch size
- Use MobileNetV2 instead of VGG16
- Enable mixed precision training

## Environmental Impact

Proper waste classification helps:
- Improve recycling rates
- Reduce landfill waste
- Lower carbon emissions
- Protect environment

## License

Educational and research purposes.

## Citation

RealWaste Dataset:
```
Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste [Dataset]. 
UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G
```

## Future Enhancements

- Mobile app deployment
- Real-time video classification
- Multi-object detection
- Integration with smart bins
- Regional disposal guidelines
- Carbon footprint calculator
