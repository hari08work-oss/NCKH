"""Module tối ưu hóa MFWOA (Modified Fruit Fly Optimization Algorithm).

Module này triển khai thuật toán MFWOA để tìm kiếm siêu tham số tối ưu.
Phiên bản hiện tại là triển khai tối giản để kiểm tra cú pháp và sẽ được
thay thế bằng phiên bản đầy đủ sau khi xác nhận import thành công.
"""

from typing import Callable, Dict, Tuple, Optional
import numpy as np
from .search_spaces import unit_vector_to_params, SearchSpace


class MFWOA:
    """Lớp triển khai thuật toán MFWOA.
    
    Args:
        space: Không gian tìm kiếm (SearchSpace)
        objective_fn: Hàm mục tiêu cần tối thiểu hóa
        pop_size: Kích thước quần thể (mặc định: 12)
        max_iter: Số vòng lặp tối đa (mặc định: 30)
        seed: Giá trị khởi tạo ngẫu nhiên (mặc định: 0)
    """
    def __init__(self, space: SearchSpace, objective_fn: Callable[[Dict], float],
                 pop_size: int = 12, max_iter: int = 30, seed: int = 0):
        self.space = space
        self.dim = len(space)
        self.obj = objective_fn
        self.pop_size = int(pop_size)
        self.max_iter = int(max_iter)
        np.random.seed(seed)

    def optimize(self, progress_cb: Optional[Callable[[int, float, Dict], None]] = None, **objective_kwargs) -> Tuple[Dict, float]:
        """Chạy tối ưu hóa MFWOA và báo cáo tiến độ (tùy chọn).

        Args:
            progress_cb: Hàm callback để báo cáo tiến độ, có dạng:
                progress_cb(iter_idx, best_score, best_params)
            **objective_kwargs: Các tham số bổ sung cho hàm mục tiêu

        Returns:
            Tuple (params tốt nhất, điểm số tốt nhất)
        """
        pop = np.random.rand(self.pop_size, self.dim)
        fitness = np.full(self.pop_size, np.inf, dtype=float)

        for i in range(self.pop_size):
            params = unit_vector_to_params(pop[i], self.space)
            fitness[i] = self._safe_obj(params, **objective_kwargs)

        best_idx = int(np.argmin(fitness))
        best_pos = pop[best_idx].copy()
        best_score = float(fitness[best_idx])

        # báo cáo kết quả tốt nhất ban đầu để API/UI có thể hiển thị best_params sớm
        if progress_cb is not None:
            try:
                # dùng iter_idx = -1 để chỉ ra 'đánh giá ban đầu' để tiến độ vẫn ở 0%
                progress_cb(-1, best_score, unit_vector_to_params(best_pos, self.space))
            except Exception:
                pass

        for t in range(self.max_iter):
            a = 2.0 * (1.0 - float(t) / max(1, self.max_iter - 1))
            for i in range(self.pop_size):
                r1 = np.random.rand(self.dim)
                r2 = np.random.rand(self.dim)
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                p = np.random.rand()

                if p < 0.5:
                    if np.all(np.abs(A) < 1.0):
                        D = np.abs(C * best_pos - pop[i])
                        pop[i] = best_pos - A * D
                    else:
                        rand_idx = np.random.randint(0, self.pop_size)
                        X_rand = pop[rand_idx]
                        D = np.abs(C * X_rand - pop[i])
                        pop[i] = X_rand - A * D
                else:
                    b = 1.0
                    Dp = np.abs(best_pos - pop[i])
                    spiral = Dp * np.exp(-b * np.random.rand(self.dim)) * np.cos(2.0 * np.pi * np.random.rand(self.dim))
                    pop[i] = spiral + best_pos

                pop[i] = np.clip(pop[i], 0.0, 1.0)
                params = unit_vector_to_params(pop[i], self.space)
                val = self._safe_obj(params, **objective_kwargs)

                if val < fitness[i]:
                    fitness[i] = val

                if val < best_score:
                    best_score = val
                    best_pos = pop[i].copy()

                # Tính toán và báo cáo tiến độ chi tiết
            # Tính tiến độ dựa trên số lượng cá thể đã đánh giá
            total_evaluations = self.max_iter * self.pop_size
            completed_evaluations = t * self.pop_size + i + 1
            iter_progress = (completed_evaluations / total_evaluations) * 100
            print(f"[MFWOA] Vòng {t+1}/{self.max_iter}, Cá thể {i+1}/{self.pop_size} ({iter_progress:.1f}%) score={best_score:.6f}")
            
            # Gọi callback với tiến độ chi tiết
            if progress_cb is not None:
                try:
                    progress_cb(
                        iter_idx=t,
                        best_score=best_score,
                        best_params=unit_vector_to_params(best_pos, self.space),
                        current_individual=i,
                        total_individuals=self.pop_size,
                        progress_percent=iter_progress
                    )
                except Exception as e:
                    print(f"[MFWOA] Callback error: {e}")
                    pass

        best_params = unit_vector_to_params(best_pos, self.space)
        return best_params, best_score

    def _safe_obj(self, params, **objective_kwargs):
        """Tính giá trị hàm mục tiêu an toàn với đa mục tiêu.
        
        Returns:
            Giá trị hàm mục tiêu (float) hoặc np.inf nếu lỗi
        """
        try:
            # Gọi hàm mục tiêu và lấy các thành phần
            results = self.obj(params, **objective_kwargs)
            
            # Kiểm tra xem kết quả có phải tuple/list
            if isinstance(results, (tuple, list)):
                dice_score, other_metrics = results
                
                # Tính skill factor dựa trên các metric phụ
                # (ví dụ: tốc độ training, bộ nhớ sử dụng)
                skill = sum(other_metrics.values()) / len(other_metrics)
                
                # Kết hợp Dice score với skill factor
                combined_score = dice_score * (0.8 + 0.2 * skill)
                
                # Đảo dấu vì chúng ta muốn maximize
                return -float(combined_score)
            else:
                # Nếu chỉ trả về 1 giá trị, giả sử đó là Dice score
                return -float(results)
                
        except Exception as e:
            print(f"[MFWOA] objective failed for params {params}: {e}")
            return np.inf
