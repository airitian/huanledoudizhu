#!/usr/bin/env python3
"""分段并发下载 PyPI 的 torch wheel（单连接太慢），下完可直接 pip install 本地文件。"""
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

URL = ("https://files.pythonhosted.org/packages/3d/6c/f26ed528d197859cf8a634bbfafc3bc136f5590b6620df179d1858a34fdc/"
       "torch-2.15.0-cp313-cp313-win_amd64.whl")
OUT = "wheels/torch-2.15.0-cp313-cp313-win_amd64.whl"
NSEG = 8


def get_size():
    r = requests.head(URL, timeout=30, allow_redirects=True)
    r.raise_for_status()
    return int(r.headers['Content-Length'])


def fetch(start, end, path, retry=8):
    want = end - start + 1
    for a in range(retry):
        try:
            r = requests.get(URL, headers={'Range': f'bytes={start}-{end}'}, timeout=120, stream=True)
            r.raise_for_status()
            with open(path, 'wb') as f:
                for c in r.iter_content(65536):
                    if c:
                        f.write(c)
            if os.path.getsize(path) == want:
                return True
        except Exception as e:
            print(f'  段{start}-{end} 第{a+1}次: {e}', flush=True)
            time.sleep(2)
    return False


def main():
    os.makedirs('wheels', exist_ok=True)
    size = get_size()
    print(f'目标 {size/1048576:.1f} MB, {NSEG}段并发', flush=True)
    ss = size // NSEG
    rng = [(i*ss, size-1 if i == NSEG-1 else (i+1)*ss-1) for i in range(NSEG)]
    segs = [f'{OUT}.seg{i}' for i in range(NSEG)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=NSEG) as ex:
        futs = {ex.submit(fetch, s, e, segs[i]): i for i, (s, e) in enumerate(rng)}
        for fu in as_completed(futs):
            i = futs[fu]
            print(f'  段{i} {"完成" if fu.result() else "失败"}  {os.path.getsize(segs[i])/1048576:.1f}MB', flush=True)
    if any(os.path.getsize(s) != (e - s0 + 1) for s, (s0, e) in zip(segs, rng)):
        print('有段不完整，请重跑', flush=True)
        return
    with open(OUT, 'wb') as o:
        for s in segs:
            o.write(open(s, 'rb').read())
    for s in segs:
        os.remove(s)
    print(f'完成 {OUT} {os.path.getsize(OUT)/1048576:.1f}MB  用时{time.time()-t0:.0f}秒', flush=True)


if __name__ == '__main__':
    main()
