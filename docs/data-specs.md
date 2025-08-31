Chuẩn dữ liệu & nhãn
1. Định dạng ảnh hỗ trợ

2D: PNG/JPG (X-quang) — kênh xám (1-channel) hoặc RGB (3-channel).

Y khoa: DICOM (.dcm), NIfTI (.nii/.nii.gz) (CT/MRI/stack).

2. Cấu trúc thư mục (đề xuất)
data/
├─ raw/
│  ├─ train/
│  │  ├─ images/   # ảnh gốc
│  │  └─ masks/    # ground truth (nhị phân 0/1)
│  └─ val/
│     ├─ images/
│     └─ masks/
└─ processed/
   ├─ train/  # sau khi chuẩn hoá/resize/augment (nếu cần offline)
   └─ val/


Nếu dùng DICOM/NIfTI dạng series/volume, có thể tổ chức:

data/
└─ raw/
   ├─ patient_001/
   │  ├─ images/        # .dcm hoặc .nii.gz
   │  └─ masks/
   └─ patient_002/ ...

3. Quy ước nhãn (mask)

Nhị phân (0=background, 1=ROI). Nếu đa lớp, dùng giá trị số nguyên khác nhau (0…K).

Kích thước mask khớp với ảnh nguồn (sau resize/tiền xử lý cũng phải đồng nhất).

Định dạng lưu: PNG (2D), NIfTI (3D).

4. Tiền xử lý & chuẩn hoá

Intensity normalization:

X-quang: min-max hoặc z-score.

CT/MRI: chuẩn theo cửa sổ Hounsfield phù hợp (nếu có) trước khi z-score.

Resize về bội số 32 (vd. 256×256, 512×512).

CLAHE (tùy chọn) cho X-quang.

Augment: flip/rotate/shift/scale/elastic (online trong dataloader).

5. Metadata & tuân thủ

Loại bỏ/ẩn danh các DICOM tag định danh (name/id/birthdate…) khi lưu/log.

Không commit dữ liệu thực tế lên repo.

Ghi rõ giấy phép & nguồn dữ liệu (nếu public).

6. Split tập

Train/Val/Test theo bệnh nhân (patient-level split) tránh rò rỉ.

Lưu danh sách ID vào data-splits.json để tái lập.

7. Định nghĩa loader

src/data/loaders.py:

load_image_2d(path) -> np.ndarray (OpenCV/PIL).

load_dicom_series(dir_or_list) -> np.ndarray (SimpleITK, shape [D,H,W]).

load_nifti(path) -> np.ndarray (SimpleITK).

src/data/transforms.py: normalize, resize, clahe, to_tensor, augment_*.