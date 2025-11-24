"""
Flask Web App cho nhận diện dãy số viết tay
"""
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from PIL import Image
import io
import base64
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.recognition import (
    load_model, 
    recognize_digit_sequence,
    visualize_recognition
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Load model khi khởi động
print("Loading model...")
model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'saved_models', 'best_model.h5')
model = load_model(model_path)
if model is None:
    print("WARNING: Model chưa được train! Chạy 'python model/train.py' trước.")

@app.route('/')
def index():
    """Trang chủ"""
    return render_template('index.html')

@app.route('/recognize', methods=['POST'])
def recognize():
    """API nhận diện ảnh"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'Không có file ảnh'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'Không có file được chọn'}), 400
        
        # Đọc ảnh
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        image = np.array(image)
        
        # Convert to grayscale nếu là RGB
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Nhận diện
        if model is None:
            return jsonify({'error': 'Model chưa được train'}), 500
        
        result = recognize_digit_sequence(image, model)
        
        # Kiểm tra kết quả
        if result['num_digits'] == 0:
            return jsonify({
                'error': 'Không tìm thấy chữ số trong ảnh. Vui lòng:\n'
                         '- Viết số rõ ràng hơn, đậm hơn\n'
                         '- Chụp ảnh với ánh sáng tốt hơn\n'
                         '- Đảm bảo nền sáng, chữ đen\n'
                         '- Các số cách nhau rõ ràng'
            }), 400
        
        # Visualize
        vis_img = visualize_recognition(image, result)
        
        # Convert visualization to base64
        _, buffer = cv2.imencode('.png', vis_img)
        vis_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Trả về kết quả
        return jsonify({
            'success': True,
            'full_number': result['full_number'],
            'num_digits': result['num_digits'],
            'average_confidence': f"{result['average_confidence']*100:.2f}%",
            'digits': [
                {
                    'digit': d,
                    'confidence': f"{c*100:.2f}%"
                }
                for d, c in zip(result['recognized_digits'], result['confidences'])
            ],
            'visualization': vis_base64
        })
    
    except cv2.error as e:
        return jsonify({
            'error': 'Lỗi xử lý ảnh. Vui lòng thử ảnh khác có chất lượng tốt hơn.'
        }), 500
    except Exception as e:
        return jsonify({'error': f'Lỗi: {str(e)}'}), 500

@app.route('/test_samples')
def test_samples():
    """Lấy danh sách ảnh test mẫu"""
    samples = []
    test_dir = 'data/test_samples'
    
    if os.path.exists(test_dir):
        for category in ['phone_numbers', 'id_numbers', 'custom']:
            cat_dir = os.path.join(test_dir, category)
            if os.path.exists(cat_dir):
                files = [f for f in os.listdir(cat_dir) if f.endswith('.png')][:10]
                for f in files:
                    samples.append({
                        'category': category,
                        'filename': f,
                        'path': os.path.join(cat_dir, f)
                    })
    
    return jsonify(samples)

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Web App Nhận Diện Dãy Số Viết Tay")
    print("="*60)
    print("\nTruy cập: http://localhost:5000")
    print("\nNhấn Ctrl+C để dừng server\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
