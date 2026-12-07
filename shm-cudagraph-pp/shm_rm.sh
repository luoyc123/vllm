python3 - <<'PY'
import sys
sys.path.insert(0, '/data/linshuili/gloo_infer/patch_shm')
from shm_native import unlink

for direction in ('forward', 'feedback'):
    try:
        unlink('manual-lsl', direction)
    except FileNotFoundError:
        pass

print('旧SHM已清理')
PY