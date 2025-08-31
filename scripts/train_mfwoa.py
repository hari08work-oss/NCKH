"""Script huấn luyện sử dụng MFWOA để tìm siêu tham số tối ưu.

Cách sử dụng:
python -m scripts.train_mfwoa --data_dir path/to/data --run_name my_run
"""

import os
import json
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import numpy as np

from src.data.chest_xray import ChestXrayDataset, get_train_transform, get_val_transform
from src.models.transformer_torch import build_transformer
from src.train.trainer_torch import Trainer
from src.optim.mfwoa import MFWOA
from src.optim.search_spaces import get_transformer_search_space
from src.utils.seed import set_seed


def objective_function(trial_params: dict, data_dir: str, device: torch.device, 
                      num_epochs: int = 10, seed: int = 42) -> float:
    """Hàm mục tiêu cho MFWOA: train model với params và trả về val_dice."""
    
    # Set seed for reproducibility
    set_seed(seed)
    
    # Chuẩn bị dataset
    image_size = trial_params.get('image_size', 256)
    batch_size = trial_params.get('batch_size', 8)
    
    train_transform = get_train_transform(image_size)
    val_transform = get_val_transform(image_size)
    
    train_ds = ChestXrayDataset(data_dir, split='train', transform=train_transform, 
                               image_size=image_size)
    val_ds = ChestXrayDataset(data_dir, split='val', transform=val_transform,
                             image_size=image_size)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                            num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=4, pin_memory=True)
    
    # Khởi tạo model 
    model = build_transformer(trial_params, device=device)
    
    # Cấu hình optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=trial_params.get('learning_rate', 0.001),
        weight_decay=trial_params.get('weight_decay', 0.01)
    )
    
    # Cấu hình scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=num_epochs,
        eta_min=trial_params.get('learning_rate', 0.001) * 0.01
    )
    
    # Khởi tạo trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=num_epochs,
        device=device,
        run_name=None  # Không lưu checkpoint trong quá trình tối ưu
    )
    
    # Train và lấy kết quả validation dice score
    trainer.train()
    val_dice = trainer.best_val_dice
    
    return val_dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True, 
                        help='Thư mục chứa dữ liệu (có train/ và val/)')
    parser.add_argument('--run_name', type=str, required=True,
                        help='Tên để lưu kết quả')
    parser.add_argument('--num_particles', type=int, default=10,
                        help='Số lượng particle trong MFWOA')
    parser.add_argument('--num_iterations', type=int, default=20,
                        help='Số vòng lặp MFWOA')
    parser.add_argument('--eval_epochs', type=int, default=10,
                        help='Số epoch để đánh giá mỗi cấu hình')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    # Tạo thư mục để lưu kết quả
    output_dir = Path('artifacts') / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set up device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Khởi tạo MFWOA
    search_space = get_transformer_search_space()
    mfwoa = MFWOA(
        num_particles=args.num_particles,
        num_iterations=args.num_iterations,
        search_space=search_space,
        seed=args.seed
    )

    # Định nghĩa hàm mục tiêu với các tham số cố định
    def objective(params):
        return objective_function(
            params, args.data_dir, device,
            num_epochs=args.eval_epochs,
            seed=args.seed
        )

    # Chạy tối ưu
    best_params, best_score = mfwoa.optimize(objective)

    # Lưu kết quả tối ưu
    results = {
        'best_params': best_params,
        'best_score': float(best_score),
        'search_space': search_space,
        'args': vars(args)
    }
    
    with open(output_dir / 'mfwoa_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f'Best validation Dice score: {best_score:.4f}')
    print('Best parameters:', json.dumps(best_params, indent=2))
    print(f'Results saved to {output_dir}/mfwoa_results.json')

    # Train lại model cuối cùng với tham số tốt nhất
    print('Training final model with best parameters...')
    final_trainer = Trainer(
        model=build_transformer(best_params, device=device),
        train_loader=DataLoader(
            ChestXrayDataset(args.data_dir, split='train',
                            transform=get_train_transform(best_params['image_size']),
                            image_size=best_params['image_size']),
            batch_size=best_params['batch_size'],
            shuffle=True, num_workers=4, pin_memory=True
        ),
        val_loader=DataLoader(
            ChestXrayDataset(args.data_dir, split='val',
                            transform=get_val_transform(best_params['image_size']),
                            image_size=best_params['image_size']),
            batch_size=best_params['batch_size'],
            shuffle=False, num_workers=4, pin_memory=True
        ),
        optimizer=torch.optim.AdamW(
            model.parameters(),
            lr=best_params['learning_rate'],
            weight_decay=best_params['weight_decay']
        ),
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=100,  # train đầy đủ 100 epoch
            eta_min=best_params['learning_rate'] * 0.01
        ),
        num_epochs=100,
        device=device,
        run_name=args.run_name
    )
    final_trainer.train()


if __name__ == '__main__':
    main()
