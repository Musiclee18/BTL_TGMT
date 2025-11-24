"""
Script tải dữ liệu MNIST và chuẩn bị cho training
MNIST: 70,000 ảnh chữ số viết tay (0-9) với độ chính xác rất cao
"""
import tensorflow as tf
from tensorflow import keras
import numpy as np
import os

def download_mnist():
    """Tải và lưu dữ liệu MNIST"""
    print("Đang tải dữ liệu MNIST...")
    
    # Tải MNIST từ Keras
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    print(f"Training set: {x_train.shape[0]} ảnh")
    print(f"Test set: {x_test.shape[0]} ảnh")
    
    # Tạo thư mục lưu dữ liệu
    os.makedirs('processed', exist_ok=True)
    
    # Lưu dữ liệu
    np.save('processed/x_train.npy', x_train)
    np.save('processed/y_train.npy', y_train)
    np.save('processed/x_test.npy', x_test)
    np.save('processed/y_test.npy', y_test)
    
    print("\nĐã lưu dữ liệu vào thư mục 'processed/'")
    print(f"Kích thước mỗi ảnh: {x_train.shape[1]}x{x_train.shape[2]} pixels")
    
    return (x_train, y_train), (x_test, y_test)

if __name__ == "__main__":
    download_mnist()
