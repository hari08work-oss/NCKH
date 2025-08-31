Đặc tả API (Flask) — /health, /predict
1. Tổng quan

Base URL: http://<host>:8080/

MIME upload: multipart/form-data

Model mặc định: unet (có thể chọn transformer qua query/form).

2. OpenAPI (YAML)
openapi: 3.0.3
info:
  title: MFWOA Medical Segmentation API
  version: "1.0.0"
servers:
  - url: http://localhost:8080
paths:
  /health:
    get:
      summary: Health check
      responses:
        "200":
          description: OK
          content:
            application/json:
              schema:
                type: object
                properties:
                  status:
                    type: string
                    example: ok

  /predict:
    post:
      summary: Segmentation inference
      requestBody:
        required: true
        content:
          multipart/form-data:
            schema:
              type: object
              properties:
                file:
                  type: string
                  format: binary
                model:
                  type: string
                  enum: [unet, transformer]
                  default: unet
      responses:
        "200":
          description: Segmentation mask & info
          content:
            application/json:
              schema:
                type: object
                properties:
                  model:
                    type: string
                    example: unet
                  runtime_ms:
                    type: number
                    example: 123.4
                  dice_est:
                    type: number
                    nullable: true
                    example: 0.87
                  mask_png_base64:
                    type: string
                    description: Ảnh mask (PNG) đã mã hóa base64
                  overlay_png_base64:
                    type: string
                    description: Ảnh overlay (PNG) đã mã hóa base64
        "400":
          description: Bad Request
        "415":
          description: Unsupported Media Type
        "500":
          description: Internal Error

3. Quy ước & ràng buộc

Kích thước file: giới hạn qua cấu hình Flask (ví dụ 20MB demo).

Định dạng: PNG/JPG/DICOM/NIfTI. Server sẽ tự nhận biết; nếu không xác định được, trả 415.

Tải mô hình: thực hiện khi khởi động app; không tải lặp lại mỗi request.

Bảo mật: không lưu trữ file input lâu; dùng thư mục tạm → xoá sau xử lý; không log ảnh gốc.

4. Ví dụ curl
# Health
curl -s http://localhost:8080/health

# Predict (PNG/JPG)
curl -X POST http://localhost:8080/predict \
  -F "file=@sample.png" \
  -F "model=unet" | jq .

# Predict (DICOM/NIfTI)
curl -X POST http://localhost:8080/predict \
  -F "file=@series/0001.dcm" \
  -F "model=transformer" | jq .

5. Mã lỗi thường gặp

400: thiếu file, file rỗng, hoặc model không hợp lệ.

415: định dạng không hỗ trợ.

500: lỗi nội bộ (thiếu weights/model, hết bộ nhớ, lỗi giải mã ảnh).

6. Test API

tests/test_api.py:

/health trả 200 + {status:"ok"}.

/predict với ảnh mẫu nhỏ trả JSON đúng schema và chứa mask_png_base64.