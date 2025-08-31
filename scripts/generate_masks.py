"""Script để tạo mask từ tập ảnh sử dụng model đã huấn luyện.

Cách dùng:
python -m scripts.generate_masks --input_dir path/to/images --output_dir path/to/masks --checkpoint path/to/best.pt
"""

import os
import argparse
from pathlib import Path
import torch
from PIL import Image
import tqdm

from src.infer.predictor import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True, help='Thư mục chứa ảnh đầu vào')
    parser.add_argument('--output_dir', type=str, required=True, help='Thư mục lưu mask')
    parser.add_argument('--checkpoint', type=str, required=True, help='Đường dẫn tới model checkpoint')
    parser.add_argument('--image_size', type=int, default=256, help='Kích thước ảnh đầu vào')
    parser.add_argument('--threshold', type=float, default=0.5, help='Ngưỡng để tạo mask nhị phân')
    parser.add_argument('--morph_open', type=int, default=3, help='Kernel size cho morphology open')
    parser.add_argument('--morph_close', type=int, default=3, help='Kernel size cho morphology close')
    parser.add_argument('--keep_largest', action='store_true', help='Chỉ giữ vùng lớn nhất')
    args = parser.parse_args()

    # Tạo thư mục đầu ra nếu chưa tồn tại
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Tìm tất cả file ảnh trong thư mục đầu vào
    input_files = []
    for ext in ['.png', '.jpg', '.jpeg']:
        input_files.extend(Path(args.input_dir).glob(f'*{ext}'))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Tìm thấy {len(input_files)} ảnh, sử dụng device: {device}')
    
    # Xử lý từng ảnh
    for img_path in tqdm.tqdm(input_files):
        # Đọc ảnh
        with open(img_path, 'rb') as f:
            image_bytes = f.read()
        
        # Tạo mask
        mask_bytes, meta = predict(
            image_bytes,
            checkpoint_path=args.checkpoint,
            device=device,
            size=args.image_size,
            threshold=args.threshold,
            morph_open=args.morph_open,
            morph_close=args.morph_close,
            keep_largest=args.keep_largest
        )
        
        # Lưu mask với tên file giống ảnh gốc + suffix _mask
        output_path = Path(args.output_dir) / f"{img_path.stem}_mask.png"
        with open(output_path, 'wb') as f:
            f.write(mask_bytes)

    print(f'Đã tạo xong mask cho {len(input_files)} ảnh trong {args.output_dir}')


if __name__ == '__main__':
    main()
