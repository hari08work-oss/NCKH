"""Module tải dữ liệu cho phân đoạn ảnh X-quang ngực.

Module này cung cấp một lớp Dataset PyTorch để tải các cặp ảnh-mask
từ thư mục data/chest_xray. Ảnh và mask phải là các file PNG.
"""
import os
from typing import Tuple, List, Any
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A 
from albumentations.pytorch import ToTensorV2


def load_image_mask_filenames(data_dir: str) -> List[Tuple[str, str]]:
    """Trả về danh sách các cặp (đường dẫn ảnh, đường dẫn mask) từ data_dir/images và data_dir/masks."""
    image_dir = os.path.join(data_dir, 'images')
    mask_dir = os.path.join(data_dir, 'masks')
    if not os.path.exists(image_dir) or not os.path.exists(mask_dir):
        raise ValueError(f"Expected {image_dir} and {mask_dir} to exist")
    
    # tìm tất cả file PNG trong thư mục images
    image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith('.png')])
    pairs = []
    for img_file in image_files:
        # kỳ vọng mask tương ứng có dạng image1.png -> image1_mask.png
        base = os.path.splitext(img_file)[0]
        mask_file = f"{base}_mask.png"
        if os.path.exists(os.path.join(mask_dir, mask_file)):
            pairs.append((
                os.path.join(image_dir, img_file),
                os.path.join(mask_dir, mask_file)
            ))
    return pairs


class ChestXrayDataset(Dataset):
    """Dataset PyTorch cho phân đoạn ảnh X-quang ngực.
    
    Args:
        data_dir: đường dẫn chứa các thư mục con images/ và masks/
        transform: biến đổi tùy chọn áp dụng cho cả ảnh và mask
        image_size: kích thước để resize ảnh (mặc định: 256)
        cache_ram: nếu True, cache tất cả ảnh trong RAM (mặc định: False)
    """
    def __init__(self, data_dir: str, split: str = 'train', transform=None, image_size: int = 256, cache_ram: bool = False, **kwargs: Any):
        # Đọc danh sách ảnh từ thư mục tương ứng với split
        image_dir = os.path.join(data_dir, 'images', split)
        mask_dir = os.path.join(data_dir, 'masks', split)
        if not os.path.exists(image_dir) or not os.path.exists(mask_dir):
            raise ValueError(f"Expected {image_dir} and {mask_dir} to exist")
        
        # Tìm tất cả file PNG trong thư mục images
        image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith('.png')])
        self.pairs = []
        for img_file in image_files:
            # kỳ vọng mask tương ứng có dạng image1.png -> image1_mask.png
            base = os.path.splitext(img_file)[0]
            mask_file = f"{base}_mask.png"
            if os.path.exists(os.path.join(mask_dir, mask_file)):
                self.pairs.append((
                    os.path.join(image_dir, img_file),
                    os.path.join(mask_dir, mask_file)
                ))
                
        if not self.pairs:
            raise ValueError(f"No valid image-mask pairs found in {data_dir}/{split}")
            
        self.transform = transform
        self.image_size = int(image_size)
        self.cache_ram = bool(cache_ram)
        self._cache = {}
        # Accept and ignore extra kwargs for backward compatibility (e.g., val_split)
        # This avoids TypeError when callers pass dataset-related options that this
        # implementation doesn't use.
        _ = kwargs
        
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx in self._cache:
            return self._cache[idx]
        
        img_path, mask_path = self.pairs[idx]
        
        # tải và resize ảnh
        img = Image.open(img_path).convert('RGB')  # chuyển sang RGB cho augmentation
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        img = np.array(img)
        
        # tải và resize mask
        mask = Image.open(mask_path).convert('L')
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)
        mask = np.array(mask)
        mask = (mask > 0).astype(np.float32)
        
        if self.transform is not None:
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']  # đã là tensor từ ToTensorV2
            mask = transformed['mask']  # đã là tensor từ ToTensorV2
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).float().unsqueeze(0)
        
        result = (img, mask)
        if self.cache_ram:
            self._cache[idx] = result
        return result


def get_train_transform(image_size: int = 256) -> A.Compose:
    """Trả về transform cho tập huấn luyện với augmentation."""
    return A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
        A.OneOf([
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=0.5),
            A.GridDistortion(p=0.5),
            A.OpticalDistortion(distort_limit=1, shift_limit=0.5, p=0.5),
        ], p=0.3),
        A.OneOf([
            A.GaussNoise(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.RandomGamma(p=0.5),
        ], p=0.3),
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def get_val_transform(image_size: int = 256) -> A.Compose:
    """Trả về transform cho tập kiểm định, chỉ resize và chuẩn hóa."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def create_train_val_datasets(data_dir: str, image_size: int = 256, **kwargs) -> Tuple[Dataset, Dataset]:
    """Tạo các dataset huấn luyện/kiểm định với transform riêng."""
    train_transform = get_train_transform(image_size)
    val_transform = get_val_transform(image_size)
    
    train_ds = ChestXrayDataset(data_dir, split='train', transform=train_transform, 
                               image_size=image_size, **kwargs)
    val_ds = ChestXrayDataset(data_dir, split='val', transform=val_transform,
                             image_size=image_size, **kwargs)
    return train_ds, val_ds
