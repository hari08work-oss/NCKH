"""Triển khai mô hình Vision Transformer tích hợp vào UNet cho xử lý ảnh y tế.

Đây là kiến trúc kết hợp UNet-Transformer được tối ưu hóa cho bài toán phân đoạn ảnh y tế:
- Sử dụng cấu trúc UNet làm xương sống để giữ thông tin không gian chi tiết
- Tích hợp khối Transformer ở bottleneck để nắm bắt quan hệ toàn cục
- Hỗ trợ huấn luyện trên GPU với mixed precision
- Được thiết kế để tối ưu siêu tham số bằng MFWOA

Đặc điểm chính:
- Đầu vào: Ảnh xám 1 kênh (CT, X-quang,...)
- Đầu ra: Mask nhị phân 1 kênh (vùng bệnh lý)
- Có thể tinh chỉnh: số lớp, kích thước embedding, số head attention
"""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Khối tích chập cơ bản với hai lớp Conv2D + ReLU và dropout tùy chọn.
    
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
    """Khối downsampling: MaxPool2D + ConvBlock.
    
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
    """Khối upsampling: ConvTranspose2D + concatenate + ConvBlock.
    
    Args:
        in_ch: Số kênh đầu vào
        out_ch: Số kênh đầu ra
        dropout: Tỷ lệ dropout cho ConvBlock
        
    Note:
        Nối (concatenate) với skip connection làm tăng gấp đôi số kênh
        trước khi đưa vào ConvBlock
    """
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)  # tăng kích thước x2
        # chú ý: nối (concatenate) làm tăng gấp đôi số kênh -> ConvBlock mong đợi điều này
        self.conv = ConvBlock(in_ch, out_ch, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.size() != skip.size():
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class BottleneckTransformer(nn.Module):
    """Bottleneck sử dụng Transformer: làm phẳng bản đồ không gian -> TransformerEncoder -> reshape trở lại.

    Đầu vào: tensor (B, C, H, W)
    Các bước:
    1. Chiếu số kênh về embed_dim
    2. Làm phẳng H*W thành seq_len tokens 
    3. Chạy qua TransformerEncoder
    4. Chiếu trở lại số kênh ban đầu

    Args:
        in_ch: Số kênh đầu vào
        embed_dim: Số chiều embedding (mặc định: 128)
        num_heads: Số đầu attention (mặc định: 4)
        dropout: Tỷ lệ dropout (mặc định: 0.0)
        num_layers: Số lớp transformer (mặc định: 1)
    """
    def __init__(self, in_ch, embed_dim=128, num_heads=4, dropout=0.0, num_layers=4):
        super().__init__()
        self.in_ch = in_ch
        self.embed_dim = embed_dim
        
        # Position encoding
        self.pos_encoding = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Input projection
        self.to_embed = nn.Conv2d(in_ch, embed_dim, 1)
        
        # Transformer layers with better configurations for medical imaging
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,  # Increased feedforward dimension
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm architecture for better training
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=max(2, int(num_layers)))
        
        # Output projection
        self.to_ch = nn.Conv2d(embed_dim, in_ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        x_e = self.to_embed(x)  # (B, E, H, W)
        x_e = x_e.flatten(2).transpose(1, 2)  # (B, seq, E)
        x_t = self.transformer(x_e)  # (B, seq, E)
        x_t = x_t.transpose(1, 2).view(B, self.embed_dim, H, W)
        out = self.to_ch(x_t)
        return out


class TransformerUNet(nn.Module):
    """Mô hình UNet với bottleneck Transformer cho phân đoạn ảnh y tế.

    Kiến trúc:
    - Encoder: Các khối Down giảm kích thước (maxpool + conv)
    - Bottleneck: Transformer xử lý feature maps với nhiều lớp và position encoding
    - Decoder: Các khối Up tăng kích thước (upconv + concat + conv)
    
    Args:
        in_channels: Số kênh đầu vào (mặc định: 1 cho ảnh xám)
        out_channels: Số kênh đầu ra (mặc định: 1 cho mask nhị phân)
        base_filters: Số filter cơ bản, các layer sau tăng gấp đôi
        embed_dim: Số chiều embedding cho Transformer (nên >= 128)
        num_heads: Số đầu attention cho Transformer (nên là 4, 8 hoặc 16)
        num_layers: Số lớp transformer (nên từ 2-4 lớp)
        dropout: Tỷ lệ dropout cho toàn bộ mạng
    """
    def __init__(self, in_channels=1, out_channels=1, base_filters=32, 
                 embed_dim=256, num_heads=8, num_layers=4, dropout=0.1):
        super().__init__()
        f = base_filters  # số filter cơ bản
        
        # Encoder path
        self.inc = ConvBlock(in_channels, f, dropout)
        self.down1 = Down(f, f*2, dropout)
        self.down2 = Down(f*2, f*4, dropout)
        self.down3 = Down(f*4, f*8, dropout)
        
        # Enhanced transformer bottleneck
        self.bottleneck = BottleneckTransformer(
            in_ch=f*8,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            num_layers=num_layers
        )
        
        # Decoder path with skip connections
        self.up2 = Up(f*8, f*4, dropout)
        self.up1 = Up(f*4, f*2, dropout)
        self.up0 = Up(f*2, f, dropout)
        self.outc = nn.Conv2d(f, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        # transformer operates on x4
        x4_t = self.bottleneck(x4) + x4
        x = self.up2(x4_t, x3)
        x = self.up1(x, x2)
        x = self.up0(x, x1)
        x = self.outc(x)
        return x


def build_transformer(params: dict, device: Optional[torch.device] = None) -> nn.Module:
    """Tạo model TransformerUNet từ dict tham số.
    
    Args:
        params: Dict chứa các tham số cho model:
            - base_filters: Số filter cơ bản (mặc định: 32)
            - dropout: Tỷ lệ dropout (mặc định: 0.0)
            - embed_dim: Số chiều embedding (mặc định: 128)
            - num_heads: Số đầu attention (mặc định: 8)
            - num_layers: Số lớp transformer (mặc định: 4)
        device: Thiết bị để chạy model (CPU/GPU nếu có)
    
    Returns:
        Model TransformerUNet đã được khởi tạo trên thiết bị được chỉ định
    """
    # Get parameters with optimized defaults
    base = int(params.get('base_filters', 32))
    dropout = float(params.get('dropout', 0.1))  # Increased default dropout
    embed_dim = int(params.get('embed_dim', 256))  # Increased embedding dimension
    num_heads = int(params.get('num_heads', 8))  # More attention heads
    num_layers = int(params.get('num_layers', 4))  # Multiple transformer layers
    
    # Automatically detect GPU if available
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize model with updated parameters
    model = TransformerUNet(
        in_channels=1, 
        out_channels=1,
        base_filters=base,
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=dropout,
        num_layers=num_layers
    )
    
    # Move model to appropriate device
    model = model.to(device)
    
    # Enable autocast for mixed precision training if on GPU
    if device.type == 'cuda':
        model = torch.cuda.amp.autocast()(model)
    
    return model
 # UNETR/ViT-UNet PyTorch (tối giản)