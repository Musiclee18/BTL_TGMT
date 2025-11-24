"""
Model CNN để nhận diện chữ số viết tay với độ chính xác 98%+
Kiến trúc tối ưu cho MNIST
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

def create_digit_recognition_model(input_shape=(28, 28, 1), num_classes=10):
    """
    Tạo CNN model mạnh mẽ cho nhận diện chữ số
    
    Kiến trúc:
    - 3 Convolutional blocks với BatchNorm và Dropout
    - Global Average Pooling
    - Dense layers với regularization
    
    Target accuracy: 98%+ trên MNIST test set
    """
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # Conv Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Conv Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Conv Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        
        # Dense layers
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def compile_model(model):
    """Compile model với optimizer và loss function"""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

if __name__ == "__main__":
    # Test tạo model
    model = create_digit_recognition_model()
    model = compile_model(model)
    
    print("Model Architecture:")
    model.summary()
    
    print(f"\nTotal parameters: {model.count_params():,}")
