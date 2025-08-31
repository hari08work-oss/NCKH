"""Predictor cho demo và phục vụ inference nhanh từ một file ảnh.

Mục tiêu: cung cấp hàm `predict` tổng quát có thể:
- tải checkpoint nếu có
- tiền xử lý ảnh (resize, grayscale, normalize)
- chạy model UNet (dùng `build_unet`)
- hậu xử lý mask: threshold + morphology (open/close) + tuỳ chọn giữ thành phần lớn nhất
- trả về PNG bytes và metadata (score, threshold, timing, used_checkpoint)

Hàm được viết để dễ tích hợp với `src/api/app.py` (ví dụ: chuyển đường dẫn checkpoint từ RUNS vào).
"""

from typing import Tuple, Optional, Dict, Any
import io
import os
import time
from PIL import Image
import numpy as np
import torch
import cv2

from src.models.unet_torch import build_unet
try:
	from src.models.transformer_torch import build_transformer
except Exception:
	build_transformer = None


def preprocess_image(image_bytes: bytes, size: int = 256) -> torch.Tensor:
	"""Đọc bytes ảnh, convert sang grayscale, resize và trả về Tensor shape (1,1,H,W).

	Args:
		image_bytes: nội dung file ảnh (png/jpg hoặc các định dạng PIL hỗ trợ)
		size: kích thước vuông để resize (default 256)

	Returns:
		torch.Tensor
	"""
	img = Image.open(io.BytesIO(image_bytes)).convert('L')
	img = img.resize((size, size), resample=Image.BILINEAR)
	arr = np.array(img).astype('float32') / 255.0
	arr = arr[None, None, :, :]
	return torch.from_numpy(arr)


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
	"""Chuyển mask numpy (H,W) uint8/0-1 thành PNG bytes."""
	img = Image.fromarray((mask * 255).astype('uint8'))
	buf = io.BytesIO()
	img.save(buf, format='PNG')
	return buf.getvalue()


def load_checkpoint_if_exists(model: torch.nn.Module, checkpoint_path: Optional[str], device: torch.device) -> Optional[str]:
	"""Nếu checkpoint_path tồn tại thì load vào model và trả về path đã dùng, ngược lại trả về None."""
	if not checkpoint_path:
		return None
	if not os.path.exists(checkpoint_path):
		return None
	state = torch.load(checkpoint_path, map_location=device)
	# support both state_dict and saved dict with key 'model'
	if isinstance(state, dict) and 'state_dict' in state:
		state = state['state_dict']
	try:
		model.load_state_dict(state)
	except Exception:
		# cố gắng load partial (strict=False)
		model.load_state_dict(state, strict=False)
	return checkpoint_path


def postprocess_probs(probs: np.ndarray, threshold: float = 0.5, morph_open: int = 0, morph_close: int = 0, keep_largest: bool = False) -> np.ndarray:
	"""Từ bản đồ xác suất (H,W) -> binary mask, áp dụng morphology (Open/Close) nếu yêu cầu.

	Args:
		probs: float32 array trong [0,1]
		threshold: ngưỡng nhị phân
		morph_open: kernel size cho open (>0 để bật)
		morph_close: kernel size cho close (>0 để bật)
		keep_largest: nếu True, giữ lại thành phần liên thông lớn nhất

	Returns:
		mask uint8 (0/1)
	"""
	mask = (probs >= threshold).astype('uint8')
	if morph_open and morph_open > 0:
		k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open, morph_open))
		mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
	if morph_close and morph_close > 0:
		k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close, morph_close))
		mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
	if keep_largest:
		# giữ thành phần liên thông lớn nhất
		num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype('uint8'), connectivity=8)
		if num_labels > 1:
			# stats[0] là background
			largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
			mask = (labels == largest).astype('uint8')
	return mask


def predict(image_bytes: bytes,
			checkpoint_path: Optional[str] = None,
			model_params: Optional[dict] = None,
			device: Optional[torch.device] = None,
			size: int = 128,
			threshold: float = 0.5,
			morph_open: int = 0,
			morph_close: int = 0,
			keep_largest: bool = False,
			fast_mode: bool = False) -> Tuple[bytes, Dict[str, Any]]:
	"""Hàm inference cao cấp trả về (png_bytes, metadata).

	Metadata gồm: score (mean prob), threshold, elapsed_seconds, used_checkpoint (path or None), size
	"""
	start = time.time()
	device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
	if fast_mode:
		size = min(size, 128)
		threshold = max(threshold, 0.5)
	params = model_params or {'base_filters': 32, 'dropout': 0.0}
	model_type = str(params.get('model_type', 'unet')).lower()
	if model_type == 'transformer' and build_transformer is not None:
		model = build_transformer(params, device=device)
	else:
		model = build_unet(params, device=device)
	used_ckpt = load_checkpoint_if_exists(model, checkpoint_path, device)
	model.eval()

	x = preprocess_image(image_bytes, size=size)
	x = x.to(device)
	# use AMP if on CUDA
	if device.type == 'cuda':
		scaler = torch.cuda.amp.GradScaler(enabled=False)
		with torch.cuda.amp.autocast(enabled=True):
			with torch.no_grad():
				logits = model(x)
	else:
		with torch.no_grad():
			logits = model(x)
	probs = torch.sigmoid(logits).cpu().numpy()[0, 0]

	score = float(probs.mean())
	mask = postprocess_probs(probs, threshold=threshold, morph_open=morph_open, morph_close=morph_close, keep_largest=keep_largest)
	png = mask_to_png_bytes(mask)
	elapsed = time.time() - start
	meta = {
		'score_mean_prob': score,
		'threshold': threshold,
		'elapsed_seconds': elapsed,
		'used_checkpoint': used_ckpt,
		'size': size,
		'morph_open': morph_open,
		'morph_close': morph_close,
		'keep_largest': keep_largest,
	}
	return png, meta


def predict_with_unet(image_bytes: bytes, model_params: dict = None, device: Optional[torch.device] = None) -> Tuple[bytes, float]:
	"""Backward-compatible wrapper cũ: trả về (png_bytes, score_mean_prob)."""
	device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
	png, meta = predict(image_bytes, checkpoint_path=None, model_params=model_params, device=device)
	return png, meta['score_mean_prob']

# Lưu ý: nếu bạn muốn inference model được tối ưu bởi MFWOA/được lưu theo run_id,
# backend nên truyền `checkpoint_path` dựa trên đường dẫn convention: f"artifacts/{run_id}/best.pt"
