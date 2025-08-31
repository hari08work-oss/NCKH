Ghi chú MFWOA (Multifactorial Whale Optimization Algorithm)
1. Tóm tắt

MFWOA mở rộng từ Whale Optimization Algorithm (WOA) để giải đa nhiệm (multi-task).

Mỗi cá thể mang skill factor cho một task cụ thể; chia sẻ tri thức giữa nhiệm vụ qua cơ chế chuyển giao.

Ở đây, các “nhiệm vụ” là bài toán tối ưu siêu tham số cho UNet và Transformer (có thể khác không gian tham số).

2. Biểu diễn & không gian tham số

Vector tham số liên tục/hỗn hợp (liên tục + rời rạc).

Khai báo tại src/optim/search_spaces.py. Ví dụ:

lr ∈ [1e-5, 1e-2] (log-scale)

batch_size ∈ {4, 8, 16}

base_filters ∈ {16, 32, 64}

loss_mix ∈ [0.0, 1.0] (tỷ lệ Dice vs BCE)

aug_strength ∈ [0, 1] (cường độ augment)

threshold ∈ [0.3, 0.7] (hậu xử lý)

3. Objective function

src/train/objective.py::objective_fn(cfg):

Train rút gọn (3–5 epoch) ở 256×256 để ước lượng nhanh.

Tính Dice/IoU validation → trả về làm fitness.

Hỗ trợ early-stop và seed để kết quả ổn định.

4. Luồng MFWOA (rút gọn)

Khởi tạo quần thể (pop) với skill factor cho từng task.

Lặp: chọn nhiệm vụ theo skill → cập nhật vị trí (WOA encircling/bubble-net) → đánh giá fitness qua objective_fn.

Cập nhật X_best theo từng task và toàn cục; ghi lịch sử (log).

Dừng khi đạt n_iters hoặc hội tụ.

5. Siêu tham số MFWOA

pop_size: 10–30 (tuỳ tài nguyên).

n_iters: 20–50 (rút gọn để tiết kiệm).

Tỷ lệ chuyển giao giữa task (nếu bật): 0.1–0.3.

Ràng buộc: tự động clip tham số theo miền.

6. Đầu ra

Cấu hình tốt nhất mỗi task (UNet, Transformer), fitness (Dice/IoU).

Lịch sử tối ưu (curve theo iter).

Lưu vào outputs/mfwoa/*.json để phục vụ train full.

7. Kiểm thử

tests/test_mfwoa.py:

Determinism với seed cố định.

Ràng buộc miền giá trị.

Tối thiểu tăng fitness sau một số vòng (sanity).