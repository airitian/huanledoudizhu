"""Receive video only from the official scrcpy server via the existing ADB connection."""
import hashlib
from pathlib import Path
import secrets
import socket
import threading
import time

import adbutils
import av

VERSION = "5.1"
DIGEST = "7adb82c9634e015df3b34d7eef44a2a0fde4cd2a5d302a886e438e47f15c1739"
SERVER = Path(__file__).resolve().parents[1] / "tools" / f"scrcpy-server-v{VERSION}"


class VideoStream:
    def __init__(self, serial, cfg):
        self.device = adbutils.adb.device(serial=serial or None)
        self.cfg = cfg
        self.shell = self.sock = self.worker = None
        self.closed = threading.Event()
        self.error = None

    def start(self, on_frame, on_end):
        if hashlib.sha256(SERVER.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("scrcpy server checksum failed")
        scid = f"{secrets.randbits(31):08x}"
        remote = f"/data/local/tmp/ddz-video-{scid}.jar"
        self.device.sync.push(str(SERVER), remote)
        cmd = (f"CLASSPATH={remote} app_process / com.genymobile.scrcpy.Server {VERSION} "
               f"scid={scid} tunnel_forward=true audio=false control=false power_on=false "
               f"raw_stream=true video_codec=h264 log_level=warn cleanup=true "
               f"max_size={int(self.cfg['max_width'])} max_fps={int(self.cfg['max_fps'])} "
               f"video_bit_rate={int(self.cfg['bitrate'])}")
        self.shell = self.device.shell(cmd, stream=True)
        deadline = time.monotonic() + 5
        while True:
            try:
                self.sock = self.device.create_connection(adbutils.Network.LOCAL_ABSTRACT, f"scrcpy_{scid}")
                break
            except adbutils.AdbError:
                if time.monotonic() > deadline:
                    self.shell.conn.settimeout(0.5)
                    raise RuntimeError(self.shell.conn.recv(2048).decode(errors="replace"))
                time.sleep(0.08)
        self.worker = threading.Thread(target=self._read, args=(on_frame, on_end), daemon=True)
        self.worker.start()

    def _read(self, on_frame, on_end):
        try:
            decoder = av.CodecContext.create("h264", "r")
            decoder.thread_count = 1
            self.sock.settimeout(1)
            while not self.closed.is_set():
                try:
                    data = self.sock.recv(65536)
                except socket.timeout:
                    continue
                if not data:
                    raise EOFError("scrcpy video stream ended")
                for packet in decoder.parse(data):
                    for frame in decoder.decode(packet):
                        if not self.closed.is_set():
                            on_frame(frame.to_ndarray(format="bgr24"))
        except Exception as exc:
            if not self.closed.is_set():
                self.error = exc
                on_end()

    def stop(self):
        self.closed.set()
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()
        if self.shell is not None:
            self.shell.close()
        if self.worker is not None:
            self.worker.join(timeout=2)
