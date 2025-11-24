"""
Utilities cho xử lý ảnh và nhận diện dãy số
"""
import cv2
import numpy as np
from tensorflow import keras

def load_model(model_path='saved_models/best_model.h5'):
    """Load trained model"""
    try:
        model = keras.models.load_model(model_path)
        return model
    except:
        print(f"Không tìm thấy model tại {model_path}")
        return None

def preprocess_image(image):
    """
    Xử lý ảnh đầu vào để chuẩn bị cho model
    
    Args:
        image: numpy array hoặc PIL Image
    
    Returns:
        Preprocessed image array
    """
    # Convert to grayscale nếu cần
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Kiểm tra xem nền là đen hay trắng
    mean_val = np.mean(image)
    
    # Nếu nền đen (mean < 128), đảo ngược để có nền trắng
    if mean_val < 128:
        image = 255 - image
    
    # Threshold để tách số ra khỏi nền
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    return binary

def segment_digits(image):
    """
    Tách từng chữ số riêng lẻ từ ảnh dãy số
    
    Returns:
        List các ảnh chữ số đơn lẻ với bounding boxes
    """
    # Preprocess
    binary = preprocess_image(image)
    
    # Tìm contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Lọc và sắp xếp contours theo thứ tự từ trái sang phải
    digit_contours = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Lọc noise và contours không hợp lệ
        # - Kích thước tối thiểu
        # - Tỷ lệ khung hình hợp lý (không quá méo)
        # - Diện tích đủ lớn
        aspect_ratio = h / w if w > 0 else 0
        area = w * h
        
        if (w >= 5 and h >= 10 and 
            0.5 <= aspect_ratio <= 5.0 and 
            area >= 50):
            digit_contours.append((x, y, w, h))
    
    # Sắp xếp từ trái sang phải
    digit_contours = sorted(digit_contours, key=lambda c: c[0])
    
    # Trích xuất từng chữ số
    digits = []
    for (x, y, w, h) in digit_contours:
        # Thêm padding
        pad = 5
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(binary.shape[1], x + w + pad), min(binary.shape[0], y + h + pad)
        
        # Kiểm tra tính hợp lệ của bounding box
        if x2 <= x1 or y2 <= y1:
            continue
            
        digit_img = binary[y1:y2, x1:x2]
        
        # Kiểm tra kích thước ảnh
        if digit_img.size == 0 or digit_img.shape[0] < 3 or digit_img.shape[1] < 3:
            continue
            
        digits.append({
            'image': digit_img,
            'bbox': (x, y, w, h)
        })
    
    return digits

def prepare_digit_for_model(digit_img):
    """
    Chuẩn bị ảnh chữ số đơn lẻ cho model (28x28)
    """
    # Kiểm tra ảnh đầu vào
    if digit_img.size == 0 or digit_img.shape[0] < 1 or digit_img.shape[1] < 1:
        # Trả về ảnh trắng nếu không hợp lệ
        canvas = np.zeros((28, 28), dtype=np.uint8)
        canvas = canvas.astype('float32') / 255.0
        return canvas.reshape(1, 28, 28, 1)
    
    # Resize về 28x28 giữ nguyên aspect ratio
    h, w = digit_img.shape
    
    # Tính tỷ lệ với validation
    if h > w:
        new_h = 20
        new_w = max(1, int(w * (20 / h)))  # Đảm bảo >= 1
    else:
        new_w = 20
        new_h = max(1, int(h * (20 / w)))  # Đảm bảo >= 1
    
    # Đảm bảo kích thước hợp lệ
    new_w = max(1, min(20, new_w))
    new_h = max(1, min(20, new_h))
    
    try:
        resized = cv2.resize(digit_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    except cv2.error as e:
        # Nếu vẫn lỗi, return ảnh trắng
        canvas = np.zeros((28, 28), dtype=np.uint8)
        canvas = canvas.astype('float32') / 255.0
        return canvas.reshape(1, 28, 28, 1)
    
    # Tạo canvas 28x28
    canvas = np.zeros((28, 28), dtype=np.uint8)
    
    # Đặt ảnh vào giữa canvas
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    # Normalize
    canvas = canvas.astype('float32') / 255.0
    
    # Reshape cho model
    canvas = canvas.reshape(1, 28, 28, 1)
    
    return canvas

def recognize_digit_sequence(image, model):
    """
    Nhận diện toàn bộ dãy số từ ảnh
    
    Args:
        image: numpy array của ảnh
        model: trained keras model
    
    Returns:
        dict với recognized_digits (list), confidences (list), visualization
    """
    # Segment digits
    digits_data = segment_digits(image)
    
    if len(digits_data) == 0:
        return {
            'recognized_digits': [],
            'confidences': [],
            'full_number': '',
            'average_confidence': 0.0
        }
    
    # Recognize từng digit
    recognized = []
    confidences = []
    
    for digit_data in digits_data:
        digit_img = digit_data['image']
        
        # Prepare cho model
        processed = prepare_digit_for_model(digit_img)
        
        # Predict
        predictions = model.predict(processed, verbose=0)[0]
        digit = np.argmax(predictions)
        confidence = float(predictions[digit])
        
        recognized.append(int(digit))
        confidences.append(confidence)
    
    # Kết quả
    full_number = ''.join(map(str, recognized))
    avg_confidence = np.mean(confidences) if confidences else 0.0
    
    return {
        'recognized_digits': recognized,
        'confidences': confidences,
        'full_number': full_number,
        'average_confidence': float(avg_confidence),
        'num_digits': len(recognized)
    }

def visualize_recognition(image, result):
    """
    Vẽ kết quả nhận diện lên ảnh
    """
    # Convert to color
    if len(image.shape) == 2:
        vis_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis_img = image.copy()
    
    # Segment để lấy bounding boxes
    binary = preprocess_image(image)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digit_contours = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 5 and h > 10:
            digit_contours.append((x, y, w, h))
    
    digit_contours = sorted(digit_contours, key=lambda c: c[0])
    
    # Vẽ bounding boxes và labels
    for i, (x, y, w, h) in enumerate(digit_contours):
        if i < len(result['recognized_digits']):
            digit = result['recognized_digits'][i]
            conf = result['confidences'][i]
            
            # Chọn màu dựa trên confidence
            if conf > 0.95:
                color = (0, 255, 0)  # Xanh lá - rất chắc chắn
            elif conf > 0.85:
                color = (0, 255, 255)  # Vàng - khá chắc chắn
            else:
                color = (0, 0, 255)  # Đỏ - không chắc chắn
            
            # Vẽ box
            cv2.rectangle(vis_img, (x, y), (x+w, y+h), color, 2)
            
            # Vẽ label
            label = f"{digit} ({conf*100:.0f}%)"
            cv2.putText(vis_img, label, (x, y-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return vis_img
