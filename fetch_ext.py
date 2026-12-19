#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载 hey-three/yolo-for-han-card-tracker 的 data/huanleddz 子集(欢乐斗地主, 15类含大小王)。

只下这一个子集: 整个仓库 404MB, 但 huanleddz 只有约 90MB, 且是唯一含 joker/JOKER
标注的欢乐斗地主数据(与我们的游戏相同)。
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = "https://gh-proxy.com/https://raw.githubusercontent.com/hey-three/yolo-for-han-card-tracker/HEAD"
OUT = "dataset/ext_huanleddz"
PROXIES = ["https://gh-proxy.com/", "https://ghproxy.net/"]


def fetch(path, dst, retry=6):
    """下载单个文件, 失败时轮替代理重试。"""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return path, True, "cached"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tail = path.split("HEAD/", 1)[-1] if "HEAD/" in path else path
    for i in range(retry):
        proxy = PROXIES[i % len(PROXIES)]
        url = proxy + "https://raw.githubusercontent.com/hey-three/yolo-for-han-card-tracker/HEAD/" + tail
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            with open(dst, "wb") as f:
                f.write(r.content)
            return path, True, f"{len(r.content)//1024}KB"
        except Exception as e:
            if i == retry - 1:
                return path, False, str(e)[:60]
            time.sleep(1 + i)
    return path, False, "unknown"


def main():
    tree = json.load(open("trtree.json", encoding="utf-8"))
    want = [x["path"] for x in tree["tree"]
            if x["type"] == "blob" and x["path"].startswith("data/huanleddz/")]
    print(f"待下载 {len(want)} 个文件 -> {OUT}/", flush=True)
    ok = fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = []
        for p in want:
            rel = p[len("data/huanleddz/"):]
            futs.append(ex.submit(fetch, p, os.path.join(OUT, rel)))
        for i, fu in enumerate(as_completed(futs), 1):
            path, good, info = fu.result()
            if good:
                ok += 1
            else:
                fail += 1
                print(f"  失败 {path}: {info}", flush=True)
            if i % 30 == 0 or i == len(want):
                print(f"  进度 {i}/{len(want)}  成功 {ok} 失败 {fail}  "
                      f"用时 {time.time()-t0:.0f}s", flush=True)
    print(f"\n完成: 成功 {ok} / 失败 {fail}", flush=True)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
