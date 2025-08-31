"""Run optimization and inference locally without HTTP/Flask for a quick demo.

This script:
- creates a run_id and artifacts dir
- runs MFWOA.optimize with eval_fast=True
- loads the produced checkpoint (if any) and runs predictor.predict on a synthetic image
- writes mask to artifacts/<run_id>_pred_mask.png
"""
import sys, os, uuid, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.optim.mfwoa import MFWOA
from src.optim.search_spaces import UNET_SPACE
from src.train.objective import objective_fn
from src.infer.predictor import predict
from PIL import Image, ImageDraw

ARTIFACTS = os.path.abspath('artifacts')
os.makedirs(ARTIFACTS, exist_ok=True)

run_id = str(uuid.uuid4())
print('run_id', run_id)

# small progress callback
best_info = {'score': None, 'params': None}

def progress_cb(iter_idx, best_score, best_params):
    best_info['score'] = best_score
    best_info['params'] = best_params
    print(f'progress iter={iter_idx} best_score={best_score:.6f}')

# create optimizer and run
opt = MFWOA(UNET_SPACE, objective_fn, pop_size=4, max_iter=4, seed=0)
start = time.time()
best_params, best_score = opt.optimize(progress_cb=progress_cb, run_id=run_id, artifacts_dir=ARTIFACTS, eval_fast=True)
print('opt finished, best_score=', best_score)

ckpt_path = os.path.join(ARTIFACTS, run_id, 'best.pt')
if os.path.exists(ckpt_path):
    print('checkpoint saved at', ckpt_path)
else:
    print('no checkpoint saved')

# build a synthetic image and run predictor
img = Image.new('L', (128,128), 0)
d = ImageDraw.Draw(img)
d.ellipse((32,32,96,96), fill=255)
buf_path = os.path.join('artifacts', run_id + '_input.png')
img.save(buf_path)

with open(buf_path, 'rb') as f:
    img_bytes = f.read()

png, meta = predict(img_bytes, checkpoint_path=ckpt_path if os.path.exists(ckpt_path) else None, model_params=best_params, size=128, fast_mode=True)
out_path = os.path.join(ARTIFACTS, run_id + '_pred_mask.png')
with open(out_path, 'wb') as f:
    f.write(png)
print('wrote mask to', out_path)
print('predict meta', meta)
print('elapsed', time.time() - start)
