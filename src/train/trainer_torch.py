"""Module huấn luyện PyTorch được tối ưu hóa cho MFWOA và GPU.

Chức năng chính:
- Huấn luyện nhanh mô hình trên GPU với mixed precision
- Hỗ trợ đánh giá nhanh các cấu hình siêu tham số
- Tính toán độ đo Dice và loss trên tập validation
- Tự động phát hiện và sử dụng GPU nếu có

Quy trình sử dụng:
1. Khởi tạo trainer với model và thiết bị (GPU/CPU)
2. Chuẩn bị dữ liệu huấn luyện và validation
3. Chạy train_short() để đánh giá hiệu năng nhanh
4. Lấy kết quả Dice và loss để MFWOA tối ưu tham số
"""
from typing import Tuple, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np


def dice_coef(pred: torch.Tensor, target: torch.Tensor, eps=1e-6):
    """Tính hệ số Dice (độ đo chất lượng phân đoạn) cho một batch ảnh.
    
    Công thức: Dice = 2|X∩Y|/(|X|+|Y|)
    - X: Vùng được dự đoán 
    - Y: Vùng ground truth
    
    Tham số:
        pred: Tensor dự đoán (B,1,H,W) với giá trị từ 0-1
        target: Tensor ground truth (B,1,H,W) nhị phân 0-1
        eps: Số nhỏ để tránh chia cho 0 (mặc định: 1e-6)
    
    Kết quả:
        Giá trị Dice trung bình trên toàn batch (từ 0-1)
        - 1: Dự đoán hoàn hảo
        - 0: Dự đoán sai hoàn toàn
    """
    pred_bin = (pred > 0.5).float()
    inter = (pred_bin * target).sum(dim=(1, 2, 3))
    denom = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * inter + eps) / (denom + eps)).mean().item()


class SimpleTrainer:
    """Lớp quản lý huấn luyện với hỗ trợ GPU và tối ưu hóa hiệu năng.

    Tính năng chính:
    - Tự động phát hiện và sử dụng GPU
    - Hỗ trợ mixed precision training (AMP) 
    - Đa luồng load dữ liệu với DataLoader
    - Pin memory để tăng tốc chuyển dữ liệu GPU
    
    Thuộc tính:
        model: Mô hình cần huấn luyện (TransformerUNet)
        device: Thiết bị tính toán (GPU hoặc CPU)
        num_workers: Số luồng load dữ liệu song song
        pin_memory: Bật/tắt pin memory cho GPU
    
    Phương thức:
        train_short: Huấn luyện nhanh và trả về:
            - val_loss: Loss trên tập validation
            - val_dice: Độ đo Dice trên validation
    """

    def __init__(self, model: nn.Module, device: Optional[torch.device] = None):
        self.model = model
        self.device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        self.model.to(self.device)
        # giá trị mặc định cho hiệu suất; giữ nhỏ để CI nhanh
        self.num_workers = 2
        self.pin_memory = True if getattr(self.device, 'type', 'cpu') == 'cuda' else False

    def train_short(self, train_ds: TensorDataset, val_ds: TensorDataset,
                    lr: float = 1e-4, weight_decay: float = 0.0, batch_size: int = 8, epochs: int = 2) -> Tuple[float, float]:
        """Huấn luyện nhanh mô hình để đánh giá cấu hình tham số.

        Tham số:
            train_ds: Tập dữ liệu huấn luyện (ảnh + mask)
            val_ds: Tập dữ liệu validation
            lr: Tốc độ học (learning rate, mặc định: 1e-4)
            weight_decay: Hệ số regularization (mặc định: 0.0)
            batch_size: Số mẫu mỗi batch (mặc định: 8)
            epochs: Số epoch huấn luyện (mặc định: 2)

        Kết quả:
            Tuple gồm 2 giá trị:
            - val_loss: Loss trên tập validation
            - val_dice: Độ đo Dice trên validation
            
        Ghi chú:
            - Tự động dùng mixed precision (AMP) khi có GPU
            - Có thể tăng batch_size khi dùng GPU
            - weight_decay giúp chống overfitting
        """
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=self.num_workers, pin_memory=self.pin_memory)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=max(0, self.num_workers - 1), pin_memory=self.pin_memory)

        opt = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        use_amp = (getattr(self.device, 'type', 'cpu') == 'cuda') and hasattr(torch.cuda, 'amp')
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        for epoch in range(epochs):
            self.model.train()
            for xb, yb in train_loader:
                xb = xb.to(self.device, non_blocking=self.pin_memory)
                yb = yb.to(self.device, non_blocking=self.pin_memory)
                opt.zero_grad()
                if use_amp:
                    with torch.cuda.amp.autocast():
                        logits = self.model(xb)
                        loss = loss_fn(logits, yb)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    logits = self.model(xb)
                    loss = loss_fn(logits, yb)
                    loss.backward()
                    opt.step()

        # Bước đánh giá
        self.model.eval()
        losses = []
        dices = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(self.device, non_blocking=self.pin_memory)
                yb = yb.to(self.device, non_blocking=self.pin_memory)
                if use_amp:
                    with torch.cuda.amp.autocast():
                        logits = self.model(xb)
                else:
                    logits = self.model(xb)
                loss = loss_fn(logits, yb).item()
                probs = torch.sigmoid(logits)
                d = dice_coef(probs, yb)
                losses.append(loss)
                dices.append(d)
        return float(np.mean(losses)), float(np.mean(dices))

# vòng lặp train/val/test cho PyTorch
