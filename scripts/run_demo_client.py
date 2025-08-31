import requests, time, base64, os, sys

# Configure
API = 'http://127.0.0.1:5000'
# If you just created a run, replace this with the run_id printed earlier; otherwise script will start a new run.
START_NEW = True

if START_NEW:
    resp = requests.post(f'{API}/optimize', json={'model':'unet','pop_size':4,'max_iter':4,'eval_fast':True})
    resp.raise_for_status()
    run_id = resp.json().get('run_id')
    print('started run', run_id)
else:
    # replace with recent run id if known
    run_id = '97b4f9ff-e824-4cd5-8bd3-1d1c2cc67335'

status_url = f'{API}/optimize/status/{run_id}'
print('polling status for', run_id)
for i in range(180):
    try:
        r = requests.get(status_url, timeout=5)
        r.raise_for_status()
        j = r.json()
    except Exception as e:
        print('status req failed:', e)
        time.sleep(1)
        continue
    print(i, 'status', j.get('status'), 'progress', j.get('progress'), 'best_score', j.get('best_score'))
    if j.get('status') in ('finished','failed'):
        break
    time.sleep(1)

if j.get('status') != 'finished':
    print('run not finished:', j)
    sys.exit(1)

print('run finished, checkpoint:', j.get('checkpoint'))
# create simple input image
from PIL import Image, ImageDraw
img = Image.new('L', (128,128), 0)
d = ImageDraw.Draw(img)
d.ellipse((32,32,96,96), fill=255)
img_path = 'temp_input.png'
img.save(img_path)

files = {'image': open(img_path,'rb')}
print('calling predict...')
resp = requests.post(f'{API}/predict', files=files, data={'model':'unet','run_id':run_id}, timeout=30)
print('predict status', resp.status_code)
if resp.status_code != 200:
    print('predict error', resp.text)
    sys.exit(1)

j2 = resp.json()
if 'mask_png' in j2:
    mask_b64 = j2['mask_png']
    mask_bytes = base64.b64decode(mask_b64)
    out_path = os.path.join('artifacts', run_id + '_pred_mask.png')
    with open(out_path,'wb') as f:
        f.write(mask_bytes)
    print('wrote', out_path)
else:
    print('predict response missing mask_png:', j2)
