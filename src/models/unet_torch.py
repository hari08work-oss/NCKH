"""Triển khai UNet tối giản (PyTorch) cho demo và kiểm thử.

Module này được thiết kế đơn giản và ít phụ thuộc để sử dụng trong 
ví dụ MFWOA. Được thiết kế cho đầu vào 2D một kênh -> mask một kênh.
"""
from typing import Optional
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Khối tích chập cơ bản với 2 lớp Conv2D + ReLU và dropout tùy chọn.
    
    Args:
        in_ch: Số kênh đầu vào
        out_ch: Số kênh đầu ra
        dropout: Tỷ lệ dropout (0.0 = không dùng)
    """
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        ]
        if dropout and dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """Khối downsampling của UNet: MaxPool2D + ConvBlock.
    
    Args:
        in_ch: Số kênh đầu vào
        out_ch: Số kênh đầu ra
        dropout: Tỷ lệ dropout cho ConvBlock
    """
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(2)  # giảm kích thước 1/2
        self.conv = ConvBlock(in_ch, out_ch, dropout)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Khối upsampling của UNet: ConvTranspose2D + concatenate + ConvBlock.
    
    Args:
        in_ch: Số kênh đầu vào
        out_ch: Số kênh đầu ra
        dropout: Tỷ lệ dropout cho ConvBlock
    """
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)  # tăng kích thước x2
        self.conv = ConvBlock(in_ch, out_ch, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        # thêm padding nếu cần
        if x.size() != skip.size():
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Mô hình UNet cho phân đoạn ảnh y tế.
    
    Args:
        in_channels: Số kênh đầu vào (mặc định: 1 cho ảnh xám)
        out_channels: Số kênh đầu ra (mặc định: 1 cho mask nhị phân)
        base_filters: Số filter cơ bản, các layer sau sẽ tăng lên gấp đôi
        dropout: Tỷ lệ dropout cho tất cả các khối
    """
    def __init__(self, in_channels=1, out_channels=1, base_filters=32, dropout=0.0):
        super().__init__()
        f = base_filters  # số filter cơ bản
        self.inc = ConvBlock(in_channels, f, dropout)
        self.down1 = Down(f, f*2, dropout)
        self.down2 = Down(f*2, f*4, dropout)
        self.down3 = Down(f*4, f*8, dropout)
        self.up2 = Up(f*8, f*4, dropout)
        self.up1 = Up(f*4, f*2, dropout)
        self.up0 = Up(f*2, f, dropout)
        self.outc = nn.Conv2d(f, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up2(x4, x3)
        x = self.up1(x, x2)
        x = self.up0(x, x1)
        x = self.outc(x)
        return x


def build_unet(params: dict, device: Optional[torch.device] = None) -> nn.Module:
    """Tạo model UNet từ dict tham số.
    
    Args:
        params: Dict chứa các tham số cho UNet:
            - base_filters: Số filter cơ bản (mặc định: 32)
            - dropout: Tỷ lệ dropout (mặc định: 0.0)
        device: Thiết bị để chạy model (CPU/GPU)
    
    Returns:
        Model UNet đã được khởi tạo
    """
    base = int(params.get('base_filters', 32))
    dropout = float(params.get('dropout', 0.0))
    model = UNet(in_channels=1, out_channels=1, base_filters=base, dropout=dropout)
    if device is not None:
        model.to(device)
    return model
# UNet PyTorch