"""
Script training model nhận diện chữ số
Đạt độ chính xác 98%+ trên MNIST
"""
import tensorflow as tf
from tensorflow import keras
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from model.digit_model import create_digit_recognition_model, compile_model
import matplotlib.pyplot as plt

def load_and_preprocess_data():
    """Load và xử lý dữ liệu MNIST"""
    print("Loading MNIST data...")
    
    x_train = np.load('data/processed/x_train.npy')
    y_train = np.load('data/processed/y_train.npy')
    x_test = np.load('data/processed/x_test.npy')
    y_test = np.load('data/processed/y_test.npy')
    
    # Normalize về [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Reshape cho CNN (thêm channel dimension)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    print(f"Training set: {x_train.shape}")
    print(f"Test set: {x_test.shape}")
    
    return (x_train, y_train), (x_test, y_test)

def create_data_augmentation():
    """Tạo data augmentation để tăng khả năng generalization"""
    return keras.Sequential([
        layers.RandomRotation(0.1),  # Xoay ±10 độ
        layers.RandomTranslation(0.1, 0.1),  # Dịch chuyển 10%
        layers.RandomZoom(0.1),  # Zoom ±10%
    ])

def train_model(model, x_train, y_train, x_test, y_test, epochs=30, batch_size=128):
    """Train model với callbacks"""
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'saved_models/best_model.h5',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Training
    print("\nBắt đầu training...")
    history = model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    
    return history

def evaluate_model(model, x_test, y_test):
    """Đánh giá model trên test set"""
    print("\nĐánh giá model trên test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    
    print(f"\n{'='*50}")
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"{'='*50}\n")
    
    return test_loss, test_acc

def plot_training_history(history):
    """Vẽ biểu đồ quá trình training"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('saved_models/training_history.png', dpi=150)
    print("Đã lưu biểu đồ training vào 'saved_models/training_history.png'")

def main():
    # Tạo thư mục lưu model
    os.makedirs('saved_models', exist_ok=True)
    
    # Load data
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    
    # Tạo model
    print("\nTạo model...")
    model = create_digit_recognition_model()
    model = compile_model(model)
    model.summary()
    
    # Train model
    history = train_model(model, x_train, y_train, x_test, y_test, epochs=30)
    
    # Evaluate
    evaluate_model(model, x_test, y_test)
    
    # Save final model
    model.save('saved_models/final_model.h5')
    print("\n✓ Đã lưu model vào 'saved_models/final_model.h5'")
    
    # Plot history
    plot_training_history(history)
    
    print("\n✓ Training hoàn tất!")

if __name__ == "__main__":
    # Fix import
    from tensorflow.keras import layers
    main()
