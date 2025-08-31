"""Hàm mục tiêu được sử dụng bởi MFWOA để đánh giá siêu tham số.

Ví dụ này xây dựng một UNet từ tham số, tạo một tập dữ liệu tổng hợp nhỏ
khi không có tập dữ liệu thực, chạy huấn luyện ngắn và trả về 1 - Dice (càng thấp càng tốt).

Cải tiến: khi được gọi với `artifacts_dir` và `run_id`, hàm sẽ lưu
checkpoint mô hình tốt nhất vào `{artifacts_dir}/{run_id}/best.pt` để có thể sử dụng
sau này cho suy luận.
"""
from typing import Dict, Optional
import os
import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.models.unet_torch import build_unet
try:
    from src.models.transformer_torch import build_transformer
except Exception:
    build_transformer = None
from src.train.trainer_torch import SimpleTrainer
from src.data.chest_xray import create_train_val_datasets


def make_synthetic_dataset(num_samples=32, image_size=64):
    # tạo ảnh một kênh và mask nhị phân
    X = np.random.randn(num_samples, 1, image_size, image_size).astype('float32') * 0.1
    # tạo mask dạng hình tròn tổng hợp
    Y = np.zeros_like(X)
    for i in range(num_samples):
        cx = np.random.randint(image_size//4, 3*image_size//4)
        cy = np.random.randint(image_size//4, 3*image_size//4)
        rr = np.random.randint(image_size//8, image_size//4)
        yy, xx = np.ogrid[:image_size, :image_size]
        mask = ((yy - cy)**2 + (xx - cx)**2) <= rr**2
        Y[i,0,:,:] = mask.astype('float32')
    return X, Y


def objective_fn(params: Dict, run_id: Optional[str] = None, artifacts_dir: Optional[str] = None, eval_fast: bool = False, **kwargs) -> float:
    """Xây dựng mô hình, huấn luyện nhanh, lưu checkpoint tốt nhất (tùy chọn), trả về 1 - Dice.

    Args:
        params: dict được tạo bởi search_spaces.unit_vector_to_params
        run_id: ID tùy chọn cho lần đánh giá này (dùng để đặt tên thư mục artifact)  
        artifacts_dir: thư mục artifacts gốc nơi `{artifacts_dir}/{run_id}` sẽ được tạo
    """
    # xây dựng mô hình (mặc định là UNet, transformer nếu được yêu cầu trong params)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_type = str(params.get('model_type', 'unet')).lower()
    if model_type == 'transformer' and build_transformer is not None:
        model = build_transformer(params, device=device)
    else:
        model = build_unet(params, device=device)
    trainer = SimpleTrainer(model, device=device)

    # Trên Windows, DataLoader sử dụng 'spawn' cho num_workers>0 yêu cầu
    # module chính phải an toàn khi import. Để đảm bảo demo ổn định,
    # bắt buộc tải dữ liệu đơn luồng ở đây (không có worker processes).
    trainer.num_workers = 0
    trainer.pin_memory = False

    # Thử tải dataset thực, quay về dataset tổng hợp nếu không có
    image_size = int(params.get('image_size', 256))
    if eval_fast:
        image_size = int(params.get('fast_image_size', 32))
        epochs = int(params.get('fast_epochs', 1))
    else:
        epochs = int(params.get('eval_epochs', 2))

    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data', 'chest_xray')
    try:
        train_ds, val_ds = create_train_val_datasets(
            data_dir, 
            val_split=0.2,
            image_size=image_size,
            cache_ram=False # không cache vào RAM trong quá trình tìm siêu tham số
        )
    except (ValueError, FileNotFoundError):
        # Quay về sử dụng dataset tổng hợp
        if eval_fast:
            num_samples = int(params.get('fast_num_samples', 24))
        else:
            num_samples = 48
        X, Y = make_synthetic_dataset(num_samples=num_samples, image_size=image_size)
        # split
        split = int(0.8 * X.shape[0])
        train_ds = TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(Y[:split]))
        val_ds = TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(Y[split:]))

    # huấn luyện ngắn
    lr = float(params.get('lr', 1e-4))
    wd = float(params.get('weight_decay', 0.0))
    batch = int(params.get('batch_size', 8))

    best_dice = -1.0
    best_state = None
    # Chạy một vài epoch và lưu checkpoint tốt nhất
    for epoch in range(epochs):
        _, dice = trainer.train_short(train_ds, val_ds, lr=lr, weight_decay=wd, batch_size=batch, epochs=1)
        if dice > best_dice:
            best_dice = dice
            # get state_dict
            try:
                best_state = model.state_dict()
            except Exception:
                best_state = None

    # lưu checkpoint nếu được yêu cầu
    if artifacts_dir and run_id and best_state is not None:
        dest_dir = os.path.join(artifacts_dir, str(run_id))
        os.makedirs(dest_dir, exist_ok=True)
        ckpt_path = os.path.join(dest_dir, 'best.pt')
        torch.save({'state_dict': best_state, 'params': params}, ckpt_path)

    # mục tiêu: 1 - dice (chúng ta cần tối thiểu hóa)
    return float(1.0 - float(best_dice if best_dice >= 0 else 0.0))


# Tương thích ngược: MFWOA có thể gọi objective_fn(params) mà không cần tham số phụ.
