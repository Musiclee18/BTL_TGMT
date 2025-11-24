# 🔢 Nhận Diện Dãy Số Viết Tay

Dự án nhận diện dãy số viết tay (số điện thoại, số CCCD, v.v.) sử dụng Deep Learning với độ chính xác **95%+**

## 🎯 Tính Năng

- ✅ Nhận diện chữ số viết tay với độ chính xác cao (95%+)
- ✅ Hỗ trợ dãy số dài (số điện thoại, CCCD, ...)
- ✅ Web interface thân thiện để upload và test
- ✅ Tự động tạo dữ liệu test từ MNIST
- ✅ Visualize kết quả nhận diện với confidence score

## 📁 Cấu Trúc Dự Án

```
BTL_TGMT/
├── data/                          # Dữ liệu
│   ├── download_data.py          # Script tải MNIST dataset
│   ├── generate_sequences.py     # Tạo ảnh dãy số test
│   ├── processed/                # MNIST data đã xử lý
│   └── test_samples/             # Ảnh test mẫu
│       ├── phone_numbers/        # Số điện thoại
│       ├── id_numbers/           # Số CCCD
│       └── custom/               # Dãy số tùy chỉnh
├── model/                         # Model deep learning
│   ├── digit_model.py            # Kiến trúc CNN model
│   └── train.py                  # Script training
├── saved_models/                  # Model đã train
│   ├── best_model.h5             # Model tốt nhất
│   └── training_history.png      # Biểu đồ training
├── utils/                         # Utilities
│   └── recognition.py            # Xử lý ảnh & nhận diện
├── web_app/                       # Flask web application
│   ├── app.py                    # Flask server
│   └── templates/
│       └── index.html            # Giao diện web
└── requirements.txt               # Dependencies
```

## 🚀 Hướng Dẫn Sử Dụng

### Bước 1: Cài Đặt Dependencies

```powershell
pip install -r requirements.txt
```

### Bước 2: Tải Dữ Liệu MNIST

```powershell
cd data
python download_data.py
```

MNIST dataset chứa 70,000 ảnh chữ số viết tay (0-9) - miễn phí và chất lượng cao.

### Bước 3: Train Model

```powershell
cd ..
python model/train.py
```

Model sẽ được train trong ~30 epochs và đạt độ chính xác 98%+ trên MNIST test set. Model tốt nhất được lưu tại `saved_models/best_model.h5`.

**Kết quả mong đợi:**
- Training accuracy: ~99%
- Test accuracy: ~98%+
- Training time: ~10-20 phút (tùy GPU/CPU)

### Bước 4: Tạo Ảnh Test

```powershell
cd data
python generate_sequences.py
```

Script này tạo:
- 50 ảnh số điện thoại (10 chữ số)
- 50 ảnh số CCCD (12 chữ số)
- 30 dãy số ngẫu nhiên

Tất cả ảnh test được lưu trong `data/test_samples/`

### Bước 5: Chạy Web App

```powershell
cd web_app
python app.py
```

Truy cập: **http://localhost:5000**

## 🎨 Cách Sử Dụng Web App

1. **Upload ảnh:** Kéo thả hoặc click để chọn ảnh dãy số viết tay
2. **Xem kết quả:** 
   - Dãy số được nhận diện
   - Độ chính xác trung bình
   - Chi tiết từng chữ số với confidence score
   - Visualization với bounding boxes
3. **Test với ảnh mẫu:** Sử dụng các ảnh trong `data/test_samples/`

## 📊 Độ Chính Xác

- **Model accuracy trên MNIST:** 98%+
- **Độ chính xác thực tế trên dãy số:** 90-95%
  - Phụ thuộc vào chất lượng ảnh đầu vào
  - Khoảng cách giữa các số
  - Độ rõ nét của chữ viết

### Màu Sắc Confidence:

- 🟢 **Xanh lá (>95%):** Rất chắc chắn
- 🟡 **Vàng (85-95%):** Khá chắc chắn  
- 🔴 **Đỏ (<85%):** Không chắc chắn

## 🛠️ Công Nghệ Sử Dụng

- **Deep Learning:** TensorFlow/Keras
- **Model Architecture:** CNN với BatchNormalization và Dropout
- **Image Processing:** OpenCV, PIL
- **Web Framework:** Flask
- **Dataset:** MNIST (60,000 training + 10,000 test images)

## 📝 Chi Tiết Model

**Kiến trúc CNN:**
- 3 Convolutional blocks (32, 64, 128 filters)
- BatchNormalization sau mỗi Conv layer
- MaxPooling và Dropout để tránh overfitting
- GlobalAveragePooling
- 2 Dense layers (256, 128 units)
- Output: 10 classes (0-9)

**Training:**
- Optimizer: Adam (lr=0.001)
- Loss: Sparse Categorical Crossentropy
- Callbacks: ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
- Batch size: 128
- Epochs: 30 (với early stopping)

## 🎯 Use Cases

1. **Số điện thoại viết tay:** Digitize danh bạ, form đăng ký
2. **Số CCCD/CMND:** Xử lý hồ sơ, đơn từ
3. **Mã số sinh viên:** Chấm điểm, nhận diện bài thi
4. **Số tài khoản ngân hàng:** Xử lý phiếu gửi tiền
5. **Bất kỳ dãy số viết tay nào:** Linh hoạt với độ dài khác nhau

## 📸 Ví Dụ Ảnh Test

Kiểm tra thư mục `data/test_samples/` để xem các ảnh mẫu:

```
test_samples/
├── phone_numbers/     # 0912345678, 0987654321, ...
├── id_numbers/        # 001234567890, ...
└── custom/            # Dãy số ngẫu nhiên
```

## ⚡ Performance

- **Inference time:** <100ms cho 1 dãy số
- **Model size:** ~10MB
- **Memory usage:** ~500MB khi chạy web app

## 🔧 Troubleshooting

**Q: Model chưa được train?**
A: Chạy `python model/train.py` để train model trước

**Q: Không nhận diện được số?**
A: Kiểm tra:
- Ảnh có đủ rõ nét?
- Các số có tách biệt nhau không?
- Nền ảnh có sạch không?

**Q: Độ chính xác thấp?**
A: Thử:
- Tăng contrast của ảnh
- Crop để chỉ chứa dãy số
- Đảm bảo các số không chạm nhau

## 📚 Nguồn Dữ Liệu

**MNIST Dataset:**
- Nguồn: http://yann.lecun.com/exdb/mnist/
- Tự động tải qua Keras API
- Miễn phí 100%
- 60,000 training images
- 10,000 test images
- Kích thước: 28x28 pixels
- Format: Grayscale

## 🎓 Học Hỏi Thêm

- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- [CNN for Digit Recognition](https://www.tensorflow.org/tutorials/images/cnn)
- [Flask Documentation](https://flask.palletsprojects.com/)

## 📧 Liên Hệ

Có câu hỏi? Tạo issue trong repository!

---

**Made with ❤️ using Deep Learning**
