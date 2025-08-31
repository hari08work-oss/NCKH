Thiết kế chi tiết — MFWOA + UNet/Transformer (Medical Image Segmentation)
1. Mục tiêu & phạm vi

Bài toán: phân đoạn ảnh y khoa (X-quang/CT) để hỗ trợ phát hiện bệnh.

Kiến trúc mô hình: UNet/UNet++/UNETR/ViT-UNet (ưu tiên PyTorch; có bản tương đương TF/Keras khi cần).

Tối ưu siêu tham số bằng MFWOA nhằm tăng Dice/IoU trên tập validation.

Triển khai Flask API cho suy luận; CI/CD với GitHub Actions và AWS (ECR/ECS).

Luôn phản hồi tiếng Việt, code theo PEP8 + type hints + docstring (Google style).

2. Kiến trúc tổng thể repo
src/
├─ data/            # đọc dữ liệu & tiền xử lý (OpenCV/PIL, SimpleITK)
├─ models/          # UNet/Transformer + losses
├─ train/           # trainer, metrics, objective_fn
├─ optim/           # MFWOA + không gian tham số
├─ infer/           # predictor + export
├─ api/             # Flask app
└─ utils/           # seed, io (S3), viz overlay
tests/              # pytest cho từng module

3. Luồng xử lý chính

Nạp dữ liệu (PNG/JPG/DICOM/NIfTI) → src/data/loaders.py (OpenCV/PIL & SimpleITK).

Tiền xử lý → src/data/transforms.py (chuẩn hoá cường độ, resize bội số 32, optional CLAHE, augment).

Huấn luyện → src/train/trainer_torch.py (AMP, gradient clipping, early-stop, checkpoint best).

Tối ưu → src/optim/mfwoa.py gọi src/train/objective.py::objective_fn(cfg) (train rút gọn).

Suy luận & hậu xử lý → src/infer/predictor.py (morphology/CRF/threshold + overlay).

API → src/api/app.py (/health, /predict).

Triển khai → Docker + GitHub Actions + AWS ECR/ECS.

4. Chuẩn mã & nhật ký

Type hints, docstring cho mọi public function/class.

TensorBoard: log loss, Dice/IoU, learning rate, hình overlay (mẫu).

Không log/commit dữ liệu nhạy cảm. Với DICOM: loại bỏ tags định danh khi debug.

5. Cấu hình (ví dụ YAML)
# configs/unet_256.yaml
model:
  framework: pytorch
  arch: unet
  in_channels: 1
  out_channels: 1
  base_filters: 32
train:
  img_size: [256, 256]
  batch_size: 8
  epochs: 50
  optimizer: adam
  lr: 3.0e-4
  amp: true
  early_stop_patience: 10
loss:
  name: dice_bce_combo
metrics: [dice, iou]
augment:
  flip: true
  rotate_deg: 10
  elastic: false
postprocess:
  threshold: 0.5
  morph_open: 3
  morph_close: 3
data:
  train_dir: data/processed/train
  val_dir:   data/processed/val
  format: auto   # png|jpg|dicom|nifti|auto

6. Mô hình

UNet (PyTorch): src/models/unet_torch.py — block conv (Conv→BN→ReLU), encoder-decoder skip.

Transformer (PyTorch): src/models/transformer_torch.py — UNETR/ViT-UNet tối giản.

Losses: src/models/losses.py — DiceLoss, BCE, Focal, Combo (có trọng số).

Metrics: src/train/metrics.py — Dice, IoU (tensor-wise), optional Precision/Recall/HD95.

7. Trainer (PyTorch)

Vòng lặp train/val chuẩn; AMP (torch.cuda.amp), gradient clipping (max-norm), checkpoint best val Dice.

Early stopping theo patience.

K-fold CV (tùy chọn).

8. MFWOA (tối ưu siêu tham số)

File: src/optim/mfwoa.py (đa nhiệm/skill factor).

Không gian tham số: src/optim/search_spaces.py (lr, batch_size, depth, filters, loss_mix, aug_strength, post-threshold…).

Objective: src/train/objective.py::objective_fn(cfg) → train rút gọn (3–5 epoch, 256×256) → trả Dice/IoU val.

9. Suy luận & hậu xử lý

src/infer/predictor.py:

Tải model/weights.

Tiền xử lý input → forward → hậu xử lý (morph-open/close, CRF, threshold).

Trả mask + overlay.

src/infer/export.py: TorchScript/ONNX/SavedModel.

10. Flask API

GET /health → {status:"ok"}.

POST /predict → file (PNG/JPG/DICOM/NIfTI) + optional model → trả JSON + base64 PNG mask/overlay.

Giới hạn kích thước file; nạp model khi app khởi động.

11. DevOps

CI: .github/workflows/ci.yml → ruff/flake8, mypy, pytest, coverage artifact.

CD: .github/workflows/deploy.yml → Docker build, push ECR, update ECS (Fargate).

Artefacts mô hình trên S3, bí mật qua SSM Parameter Store.

12. Tiêu chí chấp nhận (Acceptance)

Dice/IoU val ≥ ngưỡng trong detailed-design.md (vd. Dice ≥ 0.85 tùy bài toán).

API /predict xử lý PNG/JPG/DICOM/NIfTI, trả hợp lệ < N giây (tùy tài nguyên).

Coverage ≥ 80% cho optim/, infer/, api/.