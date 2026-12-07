#!/usr/bin/env bash
set -euo pipefail

command -v numactl >/dev/null || {
    echo 'numactl is required to allocate SHM on NUMA 0' >&2
    exit 1
}

numactl --cpunodebind=0 --membind=0 python3 - <<'PY'
import mmap
import sys
from pathlib import Path
sys.path.insert(0, '/data/linshuili/gloo_infer/patch_shm')
from shm_native import channel_name, create, unlink

session = 'manual-lsl'
Path('/data/linshuili/gloo_infer/patch_shm/manual-lsl').mkdir(parents=True, exist_ok=True)
created = []
try:
    for direction, payload_bytes in (('forward', 32 * 1024 * 1024),
                                     ('feedback', 1024 * 1024)):
        create(session, direction, 4, 65536, payload_bytes)
        created.append(direction)

    # ftruncate only sets the file size. First-touch every page before either
    # GPU registers the SHM, so the payload is physically allocated on NUMA 0.
    for direction in created:
        path = Path('/dev/shm') / channel_name(session, direction).decode().lstrip('/')
        with path.open('r+b') as file, mmap.mmap(file.fileno(), 0) as region:
            for offset in range(0, len(region), mmap.PAGESIZE):
                region[offset] = region[offset]
except BaseException:
    for direction in reversed(created):
        unlink(session, direction)
    raise
print('SHM创建完成，所有页面已绑定到NUMA 0')
PY
