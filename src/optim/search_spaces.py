# định nghĩa không gian siêu tham số

"""Module định nghĩa không gian tìm kiếm cho tối ưu hóa MFWOA.

Module này mã hóa/giải mã một vector trong không gian siêu lập phương đơn vị thành
các siêu tham số cụ thể cho các thí nghiệm với UNet/Transformer.
"""
from typing import List, Tuple, Any, Dict
import numpy as np

# mỗi phần tử: (tên, kiểu, tham số)
# kiểu: 'float', 'int', 'categorical' (rời rạc)
SearchSpace = List[Tuple[str, str, Any]]  # kiểu dữ liệu cho không gian tìm kiếm

UNET_SPACE: SearchSpace = [
	("lr", "float", (1e-5, 1e-2)),
	("weight_decay", "float", (0.0, 1e-3)),
	("batch_size", "categorical", [4, 8, 16]),
	("base_filters", "categorical", [16, 32, 64]),
	("dropout", "float", (0.0, 0.5)),
]

TRANSFORMER_SPACE: SearchSpace = [
    # Optimizer params
    ("lr", "float", (1e-5, 1e-3)),
    ("weight_decay", "float", (0.0, 1e-3)),
    ("batch_size", "categorical", [4, 8, 16, 32]),
    
    # Model architecture
    ("base_filters", "categorical", [16, 32, 64]),
    ("embed_dim", "categorical", [64, 128, 256, 512]),
    ("depth", "categorical", [2, 4, 6, 8]),
    ("num_heads", "categorical", [2, 4, 8, 16]),
    ("mlp_ratio", "float", (2.0, 6.0)),
    ("dropout", "float", (0.0, 0.5)),
    
    # Loss weights
    ("dice_weight", "float", (0.2, 0.8)),
    ("focal_weight", "float", (0.2, 0.8)),
    
    # Data augmentation
    ("aug_rotate", "float", (0.0, 45.0)),
    ("aug_scale", "float", (0.8, 1.2)),
    ("aug_brightness", "float", (0.8, 1.2)),
    ("aug_contrast", "float", (0.8, 1.2))
]

def unit_vector_to_params(vector: np.ndarray, space: SearchSpace) -> Dict[str, Any]:
	"""Ánh xạ một vector trong [0,1]^D thành các tham số cụ thể theo không gian tìm kiếm.

	Args:
		vector: vector hình dạng (D,) với giá trị trong [0,1]
		space: Định nghĩa không gian tìm kiếm

	Returns:
		Dict chứa các tham số đã được giải mã
	"""
	assert len(vector) == len(space)
	params: Dict[str, Any] = {}
	for i, (name, t, p) in enumerate(space):
		v = float(np.clip(vector[i], 0.0, 1.0))
		if t == "float":
			low, high = p
			params[name] = float(low + v * (high - low))
		elif t == "int":
			low, high = p
			params[name] = int(round(low + v * (high - low)))
		elif t == "categorical":
			choices = p
			idx = int(np.floor(v * len(choices)))
			if idx == len(choices):
				idx = len(choices) - 1
			params[name] = choices[idx]
		else:
			raise ValueError(f"Unknown type {t}")
	return params

def random_unit_vector(dim: int):
	return np.random.rand(dim)

 # định nghĩa không gian siêu tham số
