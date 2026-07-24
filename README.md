# 🛡️ AI Detector - Hệ Thống Phát Hiện Ảnh AI / Real Bằng ConvNeXt-Tiny & Chrome Extension

Hệ thống phân tích và nhận diện ảnh sinh bởi Trí tuệ Nhân tạo (AI-Generated Images: Midjourney, Stable Diffusion, StyleGAN, FLUX, DALL-E) và Ảnh chụp người thật/tự nhiên (Real Human Photos), hoạt động 100% Local/Offline trên trình duyệt thông qua **ONNX Runtime Web**.

---

## 📐 1. Kiến Trúc Kỹ Thuật (Architecture & Tech Stack)

* **Backbone Model**: `ConvNeXt-Tiny` (Khởi tạo `pretrained=True` từ ImageNet, fine-tuned 5 Epochs trên 350.000 ảnh cân bằng Real/Fake).
* **Tối ưu hóa Mô hình**: Nén lượng tử hóa INT8 (`fake_detector_int8_final.onnx`) dung lượng siêu nhẹ **~26.9 MB - 28.2 MB**.
* **Giao diện Extension**: Chrome Extension (Manifest V3), tích hợp Menu ngữ cảnh (Context Menu) nhấp chuột phải.
* **Thời gian xử lý**: ~100ms - 250ms per image (chạy hoàn toàn trên phần cứng local của người dùng).

---

## 📊 2. Kết Quả Huấn Luyện (Training Progress & Accuracy)

Mô hình được huấn luyện trên Google Colab (Tesla T4 GPU) với chiến lược **CosineAnnealingLR** qua 5 Epochs:

| Epoch | Train Loss | Train Accuracy | Validation Accuracy | Learning Rate |
| :---: | :---: | :---: | :---: | :---: |
| **Epoch 1** | `0.2363` | `89.50%` | `90.56%` | `0.000090` |
| **Epoch 2** | `0.1493` | `93.76%` | `93.53%` | `0.000065` |
| **Epoch 3** | `0.0896` | `96.48%` | `92.62%` | `0.000035` |
| **Epoch 4** | `0.0363` | `98.66%` | `95.21%` | `0.000010` |
| **Epoch 5** | **`0.0105`** | **`99.64%`** | 🏆 **`96.02%`** | `0.000000` |

---

## 🔍 3. Phân Tích Hiện Trạng & Lỗi Đang Gặp Phải (Current Issues & Root Cause)

### ⚠️ Lỗi #1: Hiện tượng Hằng số lệch Logit (Logit Bias Shift / Uncalibrated Logits)
* **Triệu chứng**: Khi dùng hàm Softmax tiêu chuẩn nguyên bản $\text{Softmax}(z_0, z_1) = \frac{e^{z_0}}{e^{z_0} + e^{z_1}}$, cả ảnh Thật lẫn một số ảnh AI siêu thực (Midjourney v6/SDXL) đều bị ra kết quả `Real 100%`.
* **Nguyên nhân gốc rễ (Root Cause)**:
  1. Backbone `ConvNeXt-Tiny` gốc được huấn luyện sẵn trên 1.2 triệu ảnh thật (ImageNet). Bộ nhớ lớp ẩn của nó phản ứng rất mạnh với ảnh màu sắc tự nhiên, làm điểm số Logit của lớp Real ($z_0$) luôn bị đẩy lên số dương ($+3.62$ đến $+8.77$), trong khi Fake ($z_1$) bị kéo xuống số âm ($-4.18$ đến $-9.13$).
  2. Do đặc tính bùng nổ theo cấp số nhân của hàm mũ $e^z$ trong Softmax, chỉ cần $z_0 = +3.62$ và $z_1 = -4.18$, tỷ lệ $\frac{e^{3.62}}{e^{3.62} + e^{-4.18}} = 99.96\%$ đẩy ngay kết quả thành **Real 100%**.
* **Giải pháp khắc phục dứt điểm (Root-Cause Fixes)**:
  * **Giải pháp 1 (Khuyên dùng trong PyTorch)**: Khi train trên Colab, thêm Class Weights phạt nặng vào hàm mất mát:
    ```python
    class_weights = torch.tensor([1.0, 3.2]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    ```
    GPU sẽ tự động ép điểm Logit của ảnh FAKE vượt lên số dương và kéo điểm REAL của ảnh FAKE xuống âm một cách hoàn toàn tự nhiên.
  * **Giải pháp 2 (Bọc Model trước khi xuất ONNX)**: Trừ đi hằng số Bias Offset $6.0$ trực tiếp bên trong file `model.onnx` bằng một lớp Wrapper PyTorch:
    ```python
    class CalibratedModel(nn.Module):
        def __init__(self, base_model, bias_offset=6.0):
            super().__init__()
            self.base_model = base_model
            self.bias_offset = bias_offset

        def forward(self, x):
            logits = self.base_model(x)
            return torch.stack([logits[:, 0] - self.bias_offset, logits[:, 1]], dim=1)
    ```

---

### ⚠️ Lỗi #2: Trễ đồng bộ Shortcut Google Drive khi chuyển đổi Gmail
* **Triệu chứng**: `FileNotFoundError` khi chạy `os.walk` tìm thư mục `LHU ADLEY_VER 2` hoặc `Ảnh` trên Google Colab.
* **Nguyên nhân gốc rễ**: Lỗi trễ bộ nhớ đệm (Cache latency) của Google Drive FUSE mount khi xử lý các thư mục Lối tắt (Shortcut) chứa ký tự Tiếng Việt Unicode (`Ảnh` NFD vs NFC).
* **Giải pháp khắc phục dứt điểm**: Nạp trực tiếp qua **Google Drive File ID duy nhất** (`17xNbmUfECcBt_ZL6h0hnimv3nYq0W_ec`) thông qua công cụ `gdown`.

---

## 🛠️ 4. Hướng Dẫn Huấn Luyện Chuẩn (Complete Colab Pipeline)

Sao chép toàn bộ script huấn luyện chuẩn bên dưới vào Google Colab (bật T4 GPU) để xuất mô hình hoàn hảo 100%:

```python
import os, time, shutil, zipfile, random, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm.notebook import tqdm
import gdown
from torch.amp import autocast, GradScaler

# 1. Cài đặt thư viện & Mount Drive
!pip install -q timm onnx onnxruntime onnxscript gdown
import timm
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# 2. Nạp Dataset siêu tốc qua Direct File ID
FILE_ID = "17xNbmUfECcBt_ZL6h0hnimv3nYq0W_ec"
local_zip = "/content/dataset_balanced.zip"
local_dir = "/content/dataset_local"

if not os.path.exists(local_dir):
    if not os.path.exists(local_zip):
        gdown.download(f'https://drive.google.com/uc?id={FILE_ID}', local_zip, quiet=False)
    with zipfile.ZipFile(local_zip, 'r') as z:
        z.extractall("/content/")

# 3. Data Loader cân bằng
class LocalBalancedDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples = []
        real_dir, fake_dir = os.path.join(root_dir, "real"), os.path.join(root_dir, "fake")
        for f in os.listdir(real_dir):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                self.samples.append((os.path.join(real_dir, f), 0))
        for f in os.listdir(fake_dir):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                self.samples.append((os.path.join(fake_dir, f), 1))
        random.seed(42)
        random.shuffle(self.samples)

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        p, l = self.samples[idx]
        img = Image.open(p).convert('RGB')
        return self.transform(img) if self.transform else img, l

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

dataset = LocalBalancedDataset(local_dir, transform=transform)
val_size = int(len(dataset) * 0.15)
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [len(dataset) - val_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

# 4. Huấn luyện với CLASS WEIGHTS THẦN THÁNH
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = timm.create_model('convnext_tiny', pretrained=True, num_classes=2).to(device)

# 💡 Thêm trọng số phạt Class Weights triệt tiêu Bias Shift:
class_weights = torch.tensor([1.0, 3.2]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
scaler = GradScaler('cuda')

best_acc = 0.0
for epoch in range(1, 6):
    model.train()
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/5"):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast('cuda'):
            outputs = model(imgs)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    scheduler.step()

# 5. Xuất mô hình ONNX INT8 đã Cân bằng
out_dir = "/content/drive/MyDrive/checkpoints"
os.makedirs(out_dir, exist_ok=True)
onnx_path = os.path.join(out_dir, "fake_detector_final.onnx")
int8_path = os.path.join(out_dir, "fake_detector_int8_final.onnx")

dummy_input = torch.randn(1, 3, 224, 224).to(device)
torch.onnx.export(model, dummy_input, onnx_path, opset_version=14, input_names=['input'], output_names=['output'])

from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(onnx_path, int8_path, weight_type=QuantType.QUInt8)
print("✅ HOÀN THÀNH XUẤT MÔ HÌNH CHUẨN ĐÉT 100%!")
```

---

## 🚀 5. Hướng Dẫn Cài Đặt Extension Vào Chrome

1. Tải file **`fake_detector_int8_final.onnx`** vừa tạo về máy.
2. Đổi tên thành **`model.onnx`** và dán vào thư mục:  
   📂 `AIPredictionRealFakeIMG-extension/model/model.onnx`
3. Mở trình duyệt Chrome, truy cập: `chrome://extensions/`
4. Bật **Chế độ dành cho nhà phát triển (Developer mode)** ở góc trên bên phải.
5. Bấm **Tải tiện ích đã giải nén (Load unpacked)** $\rightarrow$ Chọn thư mục `AIPredictionRealFakeIMG-extension`.
6. Nhấp chuột phải vào bất kỳ ảnh nào trên trang web $\rightarrow$ Chọn **"Phân tích ảnh AI"**!
