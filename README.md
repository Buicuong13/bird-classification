# 🦅 Bird Detection - Phân loại các loài chim quý hiếm Việt Nam

Dự án sử dụng deep learning để phân loại các loài chim quý hiếm ở Việt Nam với mô hình EfficientNetV2-S.

## 📋 Mục lục
- [📊 Tổng quan](#-tổng-quan)
- [🗂️ Cấu trúc dự án](#️-cấu-trúc-dự-án)
- [💾 Dataset](#-dataset)
- [🔍 Trực quan hóa và xử lý dữ liệu](#-trực-quan-hóa-và-xử-lý-dữ-liệu)
- [🤖 Huấn luyện mô hình](#-huấn-luyện-mô-hình)
- [📈 Kết quả](#-kết-quả)
- [🚀 Cài đặt và chạy](#-cài-đặt-và-chạy)

## 📊 Tổng quan

Dự án này tập trung vào việc phân loại **152 loài chim quý hiếm** được liệt kê trong danh mục IIB của Việt Nam. Chúng tôi sử dụng:

- **Dataset**: ~27,000 ảnh được thu thập từ iNaturalist API
- **Model**: EfficientNetV2-S (training from scratch)
- **Kỹ thuật**: MixUp augmentation, class weighting, label smoothing

## 🗂️ Cấu trúc dự án

```
bird-detection/
├── crawl_image_data_bird_endangered.ipynb    # Thu thập và xử lý dữ liệu
├── train-data-bird-efficientnet-v2.ipynb    # Huấn luyện mô hình
├── data_bird_finally/                        # Dataset chính
│   ├── train/                               # 80% dữ liệu huấn luyện
│   ├── val/                                 # 10% dữ liệu validation  
│   └── test/                                # 10% dữ liệu test
├── endangered_birds_vietnam_2025.csv        # Danh sách loài chim
└── README.md
```

## 💾 Dataset

### Thu thập dữ liệu
- **Nguồn**: Danh sách chính thức từ [Thư viện Pháp luật Việt Nam](https://thuvienphapluat.vn/chinh-sach-phap-luat-moi/vn/ho-tro-phap-luat/tu-van-phap-luat/92087/chi-tiet-123-loai-chim-thuoc-danh-muc-nhom-iib-loai-nguy-cap-quy-hiem-tu-01-7-2025)
- **API**: iNaturalist để tải ảnh các loài
- **Số lượng**: 152 loài với ~300 ảnh/loài
- **Tổng ảnh**: ~27,000 ảnh

### Đặc điểm dataset
- ✅ **Ảnh chất lượng cao**: Hầu hết ảnh có độ phân giải từ 512x512 trở lên
- ✅ **Ảnh sạch**: Mỗi ảnh chỉ chứa một loài chim, chim ở vị trí trung tâm
- ✅ **Cân bằng tương đối**: Phân phối theo tứ phân vị để đảm bảo tính đại diện

## 🔍 Trực quan hóa và xử lý dữ liệu

File: `crawl_image_data_bird_endangered.ipynb`

### Các tính năng chính:

#### 1. **Thu thập dữ liệu từ trang web chính thức**
```python
# Crawl danh sách loài chim từ Thư viện Pháp luật
url = "https://thuvienphapluat.vn/chinh-sach-phap-luat-moi/..."
# Trích xuất: Tên tiếng Việt, Tên khoa học, Trạng thái bảo vệ
```

#### 2. **Thu thập ảnh từ iNaturalist API**
- Sử dụng ThreadPoolExecutor cho tải ảnh song song
- Giới hạn tối đa 300 ảnh/loài để tránh mất cân bằng
- Retry mechanism khi gặp lỗi network

#### 3. **Phân tích phân bố dữ liệu**
- **Histogram**: Phân bố số lượng ảnh theo loài
- **Tứ phân vị**: Chia dataset thành 4 nhóm dựa trên số lượng ảnh
  - Q1 (≤144 ảnh): 39 loài 
  - Q2 (144-180 ảnh): 38 loài
  - Q3 (180-220 ảnh): 38 loài  
  - Q4 (>220 ảnh): 37 loài

#### 4. **Biểu đồ trực quan**
- Pie charts cho phân bố tứ phân vị
- Bar charts cho top loài có nhiều/ít ảnh nhất
- Scatter plots cho correlation analysis

#### 5. **Thống kê chi tiết**
```
📈 Thống kê dataset:
- Tổng số loài: 152
- Tổng số ảnh: ~27,000
- Trung bình ảnh/loài: ~178
- Loài ít ảnh nhất: Ianthocincla konkakinhensis (21 ảnh)
- Loài nhiều ảnh nhất: Nisaetus nipalensis (300 ảnh)
```

## 🤖 Huấn luyện mô hình

File: `train-data-bird-efficientnet-v2.ipynb`

### Kiến trúc mô hình
- **Base model**: EfficientNetV2-S 
- **Classifier**: Linear layer (in_features → 152 classes)
- **Training từ scratch** (không sử dụng pretrained weights)

### Kỹ thuật tối ưu

#### 1. **Data Augmentation**
```python
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

#### 2. **Class Weighting**
```python
class_weights = sum(class_counts) / (num_classes * class_counts)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
```

#### 3. **MixUp Augmentation**
```python
def mixup(data, targets, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    indices = torch.randperm(data.size(0))
    mixed_data = lam * data + (1 - lam) * data[indices]
    return mixed_data, targets, targets[indices], lam
```

#### 4. **Optimizer và Scheduler**
```python
optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
```

#### 5. **Checkpoint và Early Stopping**
- Lưu model tốt nhất dựa trên validation accuracy
- Resume training từ checkpoint khi cần
- Lưu lịch sử training (loss, accuracy curves)

### Hyperparameters
```
Batch size: 64
Learning rate: 1e-4
Epochs: 200
Weight decay: 1e-4
Label smoothing: 0.1
MixUp alpha: 1.0
Gradient clipping: 5.0
```

## 📈 Kết quả

### Performance metrics
- **Validation Accuracy**: ~79%
- **Test Accuracy**: ~79% 
- **Training thời gian**: ~4 giờ trên GPU V100

### Phân tích chi tiết
- **Classes tốt nhất**: Một số loài đạt >90% accuracy
- **Classes khó**: Một số loài <50% accuracy do:
  - Số lượng ảnh ít
  - Đặc điểm tương tự với loài khác
  - Chất lượng ảnh không đồng đều

### Visualization kết quả
- Loss curves (train/validation)
- Accuracy curves  
- Confusion matrix cho các classes khó
- Histogram phân bố accuracy theo loài

## 🚀 Cài đặt và chạy

### Yêu cầu hệ thống
```bash
pip install torch torchvision
pip install pandas numpy matplotlib
pip install scikit-learn tqdm
pip install requests beautifulsoup4 Pillow
```

### Chạy thu thập dữ liệu
```bash
jupyter notebook crawl_image_data_bird_endangered.ipynb
```

### Chạy huấn luyện
```bash
jupyter notebook train-data-bird-efficientnet-v2.ipynb
```

### Cấu trúc thư mục cần thiết
```
data_bird_finally/
├── train/
│   ├── Accipiter_badius/
│   ├── Accipiter_gularis/
│   └── ...
├── val/
│   ├── Accipiter_badius/  
│   ├── Accipiter_gularis/
│   └── ...
└── test/
    ├── Accipiter_badius/
    ├── Accipiter_gularis/
    └── ...
```

---

## 👨‍💻 Tác giả

**Bui Cuong** - [GitHub](https://github.com/Buicuong13)

## 📝 License

Dự án này được phát hành dưới MIT License.

## 🙏 Lời cảm ơn

- **iNaturalist** - Cung cấp API và database ảnh động vật
- **Thư viện Pháp luật Việt Nam** - Danh sách chính thức các loài được bảo vệ
- **PyTorch team** - Framework deep learning mạnh mẽ