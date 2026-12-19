#!/usr/bin/env python3
"""分段并发下载 DouZero 权重 —— 网络慢时用多段并行提速。"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

P = "https://gh-proxy.com/https://raw.githubusercontent.com"
# 实测 gh-proxy.com 最快(约 0.3~3 MB/s)，ghproxy.net 极慢(约 1 KB/s)，只作偶尔兜底
PROXIES = ["https://gh-proxy.com/", "https://gh-proxy.com/",
           "https://gh-proxy.com/", "https://ghproxy.net/"]
RAW = "https://raw.githubusercontent.com"
FILES = {
    # 出牌权重(ResNet, ~14MB each)
    "resnet_landlord.ckpt": f"{RAW}/Vincentzyx/DouZero_For_HLDDZ_FullAuto/main/baselines/resnet/resnet_landlord.ckpt",
    "resnet_landlord_up.ckpt": f"{RAW}/Vincentzyx/DouZero_For_HLDDZ_FullAuto/main/baselines/resnet/resnet_landlord_up.ckpt",
    "resnet_landlord_down.ckpt": f"{RAW}/Vincentzyx/DouZero_For_HLDDZ_FullAuto/main/baselines/resnet/resnet_landlord_down.ckpt",
    # 叫牌权重(~7MB each, 可选)
    "bid_weights.pkl": f"{RAW}/Liberations/DouZero_For_HLDDZ_FullAuto/main/weights/bid_weights.pkl",
    "landlord_weights.pkl": f"{RAW}/Liberations/DouZero_For_HLDDZ_FullAuto/main/weights/landlord_weights.pkl",
    "farmer_weights.pkl": f"{RAW}/Liberations/DouZero_For_HLDDZ_FullAuto/main/weights/farmer_weights.pkl",
}
OUT = "models/douzero"
NSEG = 4


def get_size(url):
    r = requests.head(url, timeout=30, allow_redirects=True)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def fetch_seg(path_url, start, end, seg_path, retry=60):
    """断点续传：每次重试从已下载字节处接着下，避免超时后从头再来。"""
    want = end - start + 1
    for attempt in range(retry):
        have = os.path.getsize(seg_path) if os.path.exists(seg_path) else 0
        if have == want:
            return True
        if have > want:  # 异常残留，重来
            os.remove(seg_path)
            have = 0
        proxy = PROXIES[attempt % len(PROXIES)]
        url = proxy + path_url
        try:
            headers = {"Range": f"bytes={start + have}-{end}"} if have else {"Range": f"bytes={start}-{end}"}
            r = requests.get(url, headers=headers, timeout=(10, 45), stream=True)
            r.raise_for_status()
            # 代理若不认 Range 返回全文：已有部分数据时不能追加，丢弃重来
            if r.status_code == 200 and have:
                r.close()
                os.remove(seg_path)
                continue
            with open(seg_path, "ab" if have else "wb") as f:
                for chunk in r.iter_content(65536):
                    if chunk:
                        f.write(chunk)
                        have += len(chunk)
            if have == want:
                return True
        except Exception as e:
            print(f"    段 {start}-{end} 第{attempt+1}次({proxy.split('/')[2]}) 已{have/1048576:.2f}/{want/1048576:.2f}MB: {str(e)[:60]}", flush=True)
            time.sleep(1)
    return False


def download(name, url):
    dest = os.path.join(OUT, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f"[跳过] {name} 已存在 {os.path.getsize(dest)} bytes", flush=True)
        return True
    print(f"[开始] {name}", flush=True)
    # url 是 raw.githubusercontent.com 完整路径；代理前缀 + 它
    path_url = url
    size = None
    for proxy in PROXIES:
        try:
            size = get_size(proxy + path_url)
            break
        except Exception:
            continue
    if size is None:
        print(f"  [失败] {name} 无法获取大小", flush=True)
        return False
    print(f"  总大小 {size/1048576:.1f} MB, {NSEG}段并发", flush=True)
    seg_size = size // NSEG
    ranges = []
    for i in range(NSEG):
        s = i * seg_size
        e = size - 1 if i == NSEG - 1 else (s + seg_size - 1)
        ranges.append((s, e))

    segs = [f"{dest}.seg{i}" for i in range(NSEG)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=NSEG) as ex:
        futs = {ex.submit(fetch_seg, path_url, s, e, segs[i]): i
                for i, (s, e) in enumerate(ranges)}
        ok = True
        for fut in as_completed(futs):
            if not fut.result():
                ok = False
    if not ok:
        print(f"  [失败] {name} 有段未下完", flush=True)
        return False

    # 拼接
    with open(dest, "wb") as out:
        for seg in segs:
            with open(seg, "rb") as f:
                out.write(f.read())
            os.remove(seg)
    got = os.path.getsize(dest)
    dt = time.time() - t0
    print(f"  [完成] {name} {got} bytes ({got/1048576:.1f}MB) 用时{dt:.0f}s", flush=True)
    return got == size


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    targets = {k: v for k, v in FILES.items() if not only or k in only}
    results = {}
    for name, url in targets.items():
        results[name] = download(name, url)
    print("\n=== 汇总 ===", flush=True)
    for name, ok in results.items():
        print(f"  {'OK ' if ok else 'FAIL'} {name}", flush=True)
