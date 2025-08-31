"""API Flask đơn giản để khởi chạy tìm kiếm siêu tham số MFWOA và kiểm tra trạng thái.

Các endpoint:
 - GET /health -> {status: "ok"} (kiểm tra hệ thống hoạt động)
 - GET / -> giao diện web để bắt đầu tìm kiếm
 - POST /optimize -> bắt đầu tìm kiếm (chạy nền), trả về run_id
 - GET /optimize/status/<run_id> -> trạng thái/tiến độ tìm kiếm

Lưu ý: Hiện tại chỉ `model=unet` sử dụng objective_fn đã triển khai. Hỗ trợ
transformer yêu cầu triển khai objective/model cho transformer.
"""
import os
import sys
import time
from flask import Flask, request, jsonify, render_template
import base64
import threading
import uuid
import numpy as np
from typing import Dict, Any

# cho phép chạy file này trực tiếp (python src/api/app.py)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.optim.mfwoa import MFWOA
from src.optim.search_spaces import UNET_SPACE, TRANSFORMER_SPACE
from src.train.objective import objective_fn

TEMPLATES_DIR = os.path.join(ROOT, 'templates')
app = Flask(__name__, template_folder=TEMPLATES_DIR)

# lưu trữ các lần chạy trong bộ nhớ (đơn giản cho demo)
RUNS: Dict[str, Dict[str, Any]] = {}


def _init_run_state(run_id: str, model: str, pop_size: int, max_iter: int):
    """Khởi tạo trạng thái ban đầu cho một lần chạy tối ưu."""
    RUNS[run_id] = {
        'status': 'running',  # Thay đổi từ 'initializing' thành 'running'
        'model': model,
        'pop_size': pop_size,
        'max_iter': max_iter,
        'progress': 0,
        'current_iter': 0,
        'total_iters': max_iter,
        'current_individual': 0,
        'total_individuals': pop_size,
        'best_score': None,
        'best_params': None,
        'start_time': time.time(),
        'is_complete': False  # Thêm flag kiểm tra hoàn thành
    }

def _run_search_background(run_id: str, model: str, pop_size: int, max_iter: int, eval_fast: bool = False):
    """Chạy tìm kiếm siêu tham số trong luồng nền.
    
    Args:
        run_id: ID của lần chạy
        model: Loại mô hình ('unet' hoặc 'transformer')
        pop_size: Kích thước quần thể cho MFWOA
        max_iter: Số vòng lặp tối đa
        eval_fast: Nếu True, sử dụng đánh giá nhanh với ít epoch hơn
    """
    print(f"[Search] Khởi tạo tìm kiếm {model} (run_id: {run_id})")
    _init_run_state(run_id, model, pop_size, max_iter)
    
    try:
        # Chọn không gian tìm kiếm và hàm mục tiêu
        if model == 'unet':
            space = UNET_SPACE
            obj = objective_fn
        elif model == 'transformer':
            space = TRANSFORMER_SPACE
            # Bọc objective để thêm thông tin model type
            def obj_wrapper(params, **kwargs):
                params = dict(params) if isinstance(params, dict) else dict(params)
                params['model_type'] = 'transformer'
                return objective_fn(params, **kwargs)
            obj = obj_wrapper
        else:
            RUNS[run_id]['status'] = 'failed'
            RUNS[run_id]['error'] = f"Model {model} không được hỗ trợ"
            return

        # Chuẩn bị thư mục artifacts
        artifacts_dir = os.path.join(ROOT, 'artifacts')
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Khởi tạo MFWOA optimizer
        optimizer = MFWOA(space, obj, pop_size=pop_size, max_iter=max_iter, seed=0)
        
        # Callback để cập nhật tiến độ
        def progress_cb(iter_idx: int, best_score: float, best_params: dict, 
                          current_individual: int = 0, total_individuals: int = 1,
                          progress_percent: float = 0):
            try:
                if iter_idx == -1:  # Khởi tạo
                    progress = 0
                else:
                    # Chỉ cập nhật tiến độ khi có tiến triển thực sự
                    elapsed = time.time() - RUNS[run_id]['start_time']
                    # Tiến độ tính theo vòng lặp
                    if iter_idx < 0:
                        progress = 0
                    else:
                        progress = int(((iter_idx + 1) / max_iter) * 100)

                    # Nếu chưa phải vòng cuối thì không vượt quá 99%
                    if iter_idx < max_iter - 1:
                        progress = min(progress, 99)
                
                # Đảm bảo progress trong khoảng 0-100
                progress = max(0, min(99 if iter_idx < max_iter - 1 else 100, progress))
                
                # Tính điểm Dice (đảo dấu từ hàm mục tiêu)
                dice_score = 1 - best_score if best_score != np.inf else 0
                
                print(f"[Search] Vòng {iter_idx + 1}/{max_iter}, "
                      f"Cá thể {current_individual + 1}/{total_individuals} - "
                      f"Tiến độ: {progress}% - Dice: {dice_score:.4f}")
                
                # Cập nhật trạng thái
                update_dict = {
                    'progress': progress,
                    'best_score': f"{dice_score:.4f}",
                    'best_params': best_params,
                    'current_iter': iter_idx + 1,
                    'total_iters': max_iter,
                    'current_individual': current_individual + 1,
                    'total_individuals': total_individuals
                }
                
                # Chỉ cập nhật trạng thái thành finished khi thực sự hoàn thành
                if iter_idx == max_iter - 1 and current_individual == total_individuals - 1:
                    # Tăng số lượng cá thể đã hoàn thành
                    RUNS[run_id]['finished_count'] = RUNS[run_id].get('finished_count', 0) + 1
                    
                    # Chỉ đánh dấu hoàn thành khi đã xử lý hết tất cả cá thể
                    if RUNS[run_id]['finished_count'] >= (max_iter * total_individuals):
                        update_dict['is_complete'] = True
                    else:
                        # Đảm bảo status vẫn là running khi chưa hoàn thành
                        update_dict['status'] = 'running'
                    
                RUNS[run_id].update(update_dict)
            except Exception as e:
                print(f"[Search] Lỗi cập nhật tiến độ: {e}")
                pass

        print(f"[Search] Bắt đầu tối ưu hóa...")
        
        # Chạy tối ưu hóa với callback tiến độ
        best_params, best_score = optimizer.optimize(
            progress_cb=progress_cb, 
            run_id=run_id,
            artifacts_dir=artifacts_dir,
            eval_fast=eval_fast
        )
        
        # Cập nhật kết quả cuối cùng
        RUNS[run_id].update({
            'best_params': best_params,
            'best_score': f"{1-best_score:.4f}",  # Chuyển về Dice score
            'status': 'finished'
            
        })
        RUNS[run_id]['progress'] = 100
        RUNS[run_id]['is_complete'] = True
        
        # Kiểm tra và lưu đường dẫn checkpoint
        ckpt_path = os.path.join(artifacts_dir, run_id, 'best.pt')
        if os.path.exists(ckpt_path):
            RUNS[run_id]['checkpoint'] = ckpt_path
            print(f"[Search] Đã lưu model tốt nhất tại: {ckpt_path}")
        
        print(f"[Search] Hoàn thành! Score cuối cùng: {1-best_score:.4f}")
        
        # Chỉ cập nhật trạng thái thành finished khi đã xác nhận hoàn thành
        if RUNS[run_id].get('is_complete', False):
            RUNS[run_id]['status'] = 'finished'
            
    except Exception as e:
        print(f"[Search] Lỗi: {str(e)}")
        RUNS[run_id].update({
            'status': 'failed',
            'error': str(e)
        })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/')
def index():
    return render_template('home.html')

@app.route('/optimize-ui')
def optimize_ui():
    return render_template('optimize.html')

@app.route('/predict-ui')
def predict_ui():
    return render_template('predict.html')

@app.route('/guide')
def guide():
    return render_template('guide.html')


@app.route('/optimize', methods=['POST'])
def optimize():
    data = request.get_json() or {}
    model = data.get('model', 'unet')
    pop_size = int(data.get('pop_size', 8))
    max_iter = int(data.get('max_iter', 12))
    # từ chối bắt đầu tối ưu hóa mới nếu một tiến trình đang chờ/đang chạy
    if any(info.get('status') in ('queued', 'running') for info in RUNS.values()):
        return jsonify({'error': 'another optimization is already in progress'}), 409

    run_id = str(uuid.uuid4())
    eval_fast = bool(data.get('eval_fast', False))
    # Khởi tạo với running status và các trường tracking cần thiết
    RUNS[run_id] = {
        'status': 'running',
        'model': model,
        'pop_size': pop_size,
        'max_iter': max_iter,
        'eval_fast': eval_fast,
        'progress': 0,
        'current_iter': 0,
        'total_iters': max_iter,
        'current_individual': 0,
        'total_individuals': pop_size,
        'best_score': None,
        'best_params': None,
        'start_time': time.time(),
        'is_complete': False,
        'finished_count': 0  # Thêm counter để đếm số lượng cá thể đã hoàn thành
    }
    thread = threading.Thread(target=_run_search_background, args=(run_id, model, pop_size, max_iter, eval_fast), daemon=True)
    RUNS[run_id]['thread'] = thread
    thread.start()
    return jsonify({'run_id': run_id, 'status': 'running'})


@app.route('/optimize/status/<run_id>', methods=['GET'])
def optimize_status(run_id: str):
    info = RUNS.get(run_id)
    if not info:
        return jsonify({'error': 'run_id not found'}), 404
    
    # Kiểm tra và cập nhật trạng thái
    if info['status'] == 'running':
        # Kiểm tra xem thread có còn sống không
        thread = info.get('thread')
        if thread and not thread.is_alive():
            if info.get('error'):
                info['status'] = 'failed'
            elif info.get('is_complete', False):
                info['status'] = 'finished'
            else:
                info['status'] = 'stopped'
                
    # Đảm bảo tiến độ 100% chỉ khi thực sự hoàn thành
    progress = info.get('progress', 0)
    if info['status'] != 'finished':
        progress = min(progress, 99)
        
    # Lọc thông tin cần thiết và định dạng
    out = {
        'status': info.get('status', 'unknown'),
        'progress': progress,
        'best_score': info.get('best_score', '-'),
        'current_iter': info.get('current_iter', 0),
        'total_iters': info.get('total_iters', 0),
        'current_individual': info.get('current_individual', 0),
        'total_individuals': info.get('total_individuals', 0),
        'error': info.get('error', None)
    }
    
    # Thêm thông tin chi tiết nếu có
    if info.get('best_params'):
        out['best_params'] = info['best_params']
    if info.get('checkpoint'):
        out['checkpoint'] = info['checkpoint']
        
    return jsonify(out)


@app.route('/predict', methods=['POST'])
def predict():
    # chấp nhận form multipart với 'image' và tùy chọn 'model'
    if 'image' not in request.files:
        return jsonify({'error': 'no image uploaded'}), 400
    image = request.files['image'].read()
    model = request.form.get('model', 'unet')
    try:
        from src.infer.predictor import predict
        # nếu người dùng cung cấp run_id, thử sử dụng checkpoint của nó
        run_id = request.form.get('run_id')
        ckpt = None
        if run_id:
            candidate = os.path.join(ROOT, 'artifacts', run_id, 'best.pt')
            if os.path.exists(candidate):
                ckpt = candidate
        # xây dựng tham số mô hình cho predictor
        model_params = None
        if model == 'transformer':
            model_params = {'model_type': 'transformer'}
        png_bytes, meta = predict(image, checkpoint_path=ckpt, model_params=model_params)
        mask_b64 = base64.b64encode(png_bytes).decode('ascii')
        return jsonify({'mask_png': mask_b64, 'meta': meta})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Chạy không có debug/reloader để tránh khởi động lại quá trình trong các tác vụ nền dài
    app.run(host='0.0.0.0', port=5000, debug=False)
