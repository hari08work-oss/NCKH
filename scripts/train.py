"""
Script huấn luyện mô hình phân đoạn ảnh X-quang.
Hỗ trợ UNet và Transformer với các tùy chọn khác nhau.
"""

import os
import sys
import argparse
import torch
from datetime import datetime

# Thêm thư mục gốc vào PYTHONPATH
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.models.unet_torch import UNet
from src.models.transformer_torch import TransformerUNet
from src.train.trainer_torch import Trainer
from src.train.metrics import dice_score, iou_score
from src.utils.seed import set_seed
from src.data.chest_xray import ChestXrayDataset
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

def parse_args():
    parser = argparse.ArgumentParser(description='Huấn luyện mô hình phân đoạn ảnh X-quang')
    
    # Tham số chung
    parser.add_argument('--model', type=str, default='unet', choices=['unet', 'transformer'],
                        help='Loại mô hình (unet hoặc transformer)')
    parser.add_argument('--data_dir', type=str, default='data/chest_xray',
                        help='Thư mục chứa dữ liệu')
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Thư mục lưu kết quả')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Kích thước batch')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Số epoch huấn luyện')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Số worker cho data loading')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device để huấn luyện (cuda/cpu)')
    
    # Tham số cho UNet
    parser.add_argument('--unet_depth', type=int, default=4,
                        help='Độ sâu của UNet')
    parser.add_argument('--unet_base_filters', type=int, default=32,
                        help='Số filter cơ bản của UNet')
    
    # Tham số cho Transformer
    parser.add_argument('--transformer_heads', type=int, default=8,
                        help='Số head trong transformer')
    parser.add_argument('--transformer_layers', type=int, default=6,
                        help='Số layer transformer')
    parser.add_argument('--transformer_dim', type=int, default=256,
                        help='Kích thước hidden của transformer')
    
    # Tham số augmentation
    parser.add_argument('--aug_prob', type=float, default=0.5,
                        help='Xác suất áp dụng augmentation')
    
    return parser.parse_args()

def get_transforms(args, is_train=True):
    if is_train:
        return A.Compose([
            A.RandomRotate90(p=args.aug_prob),
            A.HorizontalFlip(p=args.aug_prob),
            A.VerticalFlip(p=args.aug_prob),
            A.GaussNoise(p=args.aug_prob),
            A.RandomBrightnessContrast(p=args.aug_prob),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=args.aug_prob),
            A.OneOf([
                A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=1),
                A.GridDistortion(p=1),
                A.OpticalDistortion(distort_limit=1, shift_limit=0.5, p=1),
            ], p=args.aug_prob),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])

def create_model(args):
    if args.model == 'unet':
        return UNet(
            in_channels=3,
            num_classes=1,
            depth=args.unet_depth,
            base_filters=args.unet_base_filters
        )
    else:
        return TransformerUNet(
            in_channels=3,
            out_channels=1,
            base_filters=32,
            embed_dim=args.transformer_dim,
            num_heads=args.transformer_heads,
            dropout=0.1
        )

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Tạo thư mục đầu ra
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{args.model}_{timestamp}"
    output_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Chuẩn bị dữ liệu
    train_dataset = ChestXrayDataset(
        data_dir=args.data_dir,
        split='train',
        transform=get_transforms(args, is_train=True)
    )
    val_dataset = ChestXrayDataset(
        data_dir=args.data_dir,
        split='val',
        transform=get_transforms(args, is_train=False)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Tạo mô hình
    model = create_model(args)
    model = model.to(args.device)
    
    # Optimizer và scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=10,
        verbose=True
    )
    
    # Khởi tạo trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=args.device,
        num_epochs=args.epochs,
        checkpoint_dir=output_dir,
        metrics={'dice': dice_score, 'iou': iou_score}
    )
    
    # Huấn luyện
    best_model, best_score = trainer.train()
    
    # Lưu kết quả và config
    torch.save(best_model.state_dict(), os.path.join(output_dir, 'best_model.pt'))
    with open(os.path.join(output_dir, 'config.txt'), 'w') as f:
        for arg in vars(args):
            f.write(f'{arg}: {getattr(args, arg)}\n')
    
    print(f"\nHuấn luyện hoàn tất! Kết quả đã được lưu tại: {output_dir}")
    print(f"Điểm số tốt nhất (Dice): {best_score:.4f}")

if __name__ == '__main__':
    main()
