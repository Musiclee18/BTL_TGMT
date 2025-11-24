"""
Tạo ảnh dãy số viết tay từ MNIST dataset
Dùng để test nhận diện số điện thoại, số CCCD, v.v.
"""
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import random
import os

def load_mnist_data():
    """Load dữ liệu MNIST đã tải"""
    x_train = np.load('processed/x_train.npy')
    y_train = np.load('processed/y_train.npy')
    return x_train, y_train

def create_digit_sequence(digits, x_train, y_train, spacing=5, noise_level=0.1):
    """
    Tạo ảnh dãy số từ các chữ số MNIST
    
    Args:
        digits: list các chữ số cần tạo, vd [0,9,1,2,3,4,5,6,7,8]
        x_train: dữ liệu MNIST
        y_train: labels MNIST
        spacing: khoảng cách giữa các số (pixels)
        noise_level: mức độ nhiễu thêm vào
    """
    digit_images = []
    
    # Lấy ảnh ngẫu nhiên cho mỗi chữ số
    for digit in digits:
        indices = np.where(y_train == digit)[0]
        idx = random.choice(indices)
        img = x_train[idx]
        
        # Thêm một chút biến đổi ngẫu nhiên
        if random.random() > 0.5:
            # Xoay nhẹ
            angle = random.uniform(-10, 10)
            h, w = img.shape
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            img = cv2.warpAffine(img, M, (w, h), borderValue=0)
        
        digit_images.append(img)
    
    # Ghép các ảnh lại với nhau
    height = 28
    width = 28 * len(digits) + spacing * (len(digits) - 1)
    sequence_img = np.zeros((height, width), dtype=np.uint8)
    
    x_offset = 0
    for img in digit_images:
        sequence_img[:, x_offset:x_offset+28] = img
        x_offset += 28 + spacing
    
    # Thêm padding
    pad = 10
    sequence_img = cv2.copyMakeBorder(sequence_img, pad, pad, pad, pad, 
                                      cv2.BORDER_CONSTANT, value=0)
    
    # Thêm một chút nhiễu
    if noise_level > 0:
        noise = np.random.normal(0, noise_level * 255, sequence_img.shape)
        sequence_img = np.clip(sequence_img + noise, 0, 255).astype(np.uint8)
    
    return sequence_img

def generate_phone_numbers(x_train, y_train, num_samples=50):
    """Tạo ảnh số điện thoại (10 chữ số)"""
    os.makedirs('test_samples/phone_numbers', exist_ok=True)
    
    print("Đang tạo ảnh số điện thoại...")
    for i in range(num_samples):
        # Tạo số điện thoại ngẫu nhiên
        digits = [random.randint(0, 9) for _ in range(10)]
        phone = ''.join(map(str, digits))
        
        # Tạo ảnh
        img = create_digit_sequence(digits, x_train, y_train, 
                                    spacing=random.randint(3, 8),
                                    noise_level=random.uniform(0, 0.15))
        
        # Lưu file
        filename = f'test_samples/phone_numbers/phone_{phone}_{i}.png'
        cv2.imwrite(filename, img)
    
    print(f"Đã tạo {num_samples} ảnh số điện thoại")

def generate_id_numbers(x_train, y_train, num_samples=50):
    """Tạo ảnh số CCCD (12 chữ số)"""
    os.makedirs('test_samples/id_numbers', exist_ok=True)
    
    print("Đang tạo ảnh số CCCD...")
    for i in range(num_samples):
        # Tạo số CCCD ngẫu nhiên
        digits = [random.randint(0, 9) for _ in range(12)]
        id_num = ''.join(map(str, digits))
        
        # Tạo ảnh
        img = create_digit_sequence(digits, x_train, y_train,
                                    spacing=random.randint(3, 8),
                                    noise_level=random.uniform(0, 0.15))
        
        # Lưu file
        filename = f'test_samples/id_numbers/id_{id_num}_{i}.png'
        cv2.imwrite(filename, img)
    
    print(f"Đã tạo {num_samples} ảnh số CCCD")

def generate_custom_sequences(x_train, y_train, num_samples=30):
    """Tạo dãy số ngẫu nhiên với độ dài khác nhau"""
    os.makedirs('test_samples/custom', exist_ok=True)
    
    print("Đang tạo dãy số tùy chỉnh...")
    for i in range(num_samples):
        # Độ dài ngẫu nhiên từ 5-15 chữ số
        length = random.randint(5, 15)
        digits = [random.randint(0, 9) for _ in range(length)]
        sequence = ''.join(map(str, digits))
        
        # Tạo ảnh
        img = create_digit_sequence(digits, x_train, y_train,
                                    spacing=random.randint(2, 10),
                                    noise_level=random.uniform(0, 0.2))
        
        # Lưu file
        filename = f'test_samples/custom/seq_{sequence}_{i}.png'
        cv2.imwrite(filename, img)
    
    print(f"Đã tạo {num_samples} ảnh dãy số tùy chỉnh")

if __name__ == "__main__":
    # Load dữ liệu MNIST
    print("Loading MNIST data...")
    x_train, y_train = load_mnist_data()
    
    # Tạo các loại ảnh test
    generate_phone_numbers(x_train, y_train, num_samples=50)
    generate_id_numbers(x_train, y_train, num_samples=50)
    generate_custom_sequences(x_train, y_train, num_samples=30)
    
    print("\n✓ Hoàn thành! Kiểm tra thư mục 'test_samples/' để xem ảnh")
