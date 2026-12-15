"""Read 1920x1080 frames directly from a local MuMu instance."""
import ctypes
import json
from pathlib import Path
import re
import subprocess
import weakref

import cv2
import numpy as np


class MuMuDisplay:
    def __init__(self, root, version, instance):
        library = root / "nx_device" / version / "shell/sdk/external_renderer_ipc.dll"
        self.dll = ctypes.CDLL(str(library))
        self.dll.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        self.handle = self.dll.nemu_connect(str(root), instance)
        if self.handle <= 0:
            raise RuntimeError("MuMu display connection failed")
        self.close = weakref.finalize(self, self.dll.nemu_disconnect, self.handle)
        self.width = ctypes.c_int()
        self.height = ctypes.c_int()
        self.capture(0, None)
        self.buffer = np.empty((1080, 1920, 4), np.uint8)

    def capture(self, size, pointer):
        result = self.dll.nemu_capture_display(self.handle, 0, size, ctypes.byref(self.width),
                                               ctypes.byref(self.height), pointer)
        if result or (self.width.value, self.height.value) != (1920, 1080):
            raise RuntimeError(f"MuMu capture failed ({result}, {self.width.value}x{self.height.value})")

    def frame(self):
        self.capture(self.buffer.nbytes, ctypes.c_void_p(self.buffer.ctypes.data))
        return cv2.cvtColor(self.buffer[::-1], cv2.COLOR_RGBA2BGR)

    @classmethod
    def for_adb(cls, adb, serial):
        endpoint = re.fullmatch(r"(?:127\.0\.0\.1|localhost):([0-9]+)", serial)
        manager = Path(adb).with_name("MuMuManager.exe")
        if not endpoint or not manager.is_file():
            return None
        try:
            output = subprocess.check_output([str(manager), "info", "--vmindex", "all"],
                                             timeout=5, stderr=subprocess.PIPE)
            instances = json.loads(output)
            matches = [item for item in instances.values()
                       if item.get("is_android_started") and item.get("adb_host_ip") in ("127.0.0.1", "localhost")
                       and str(item.get("adb_port")) == endpoint[1]]
            if len(matches) == 1:
                item = matches[0]
                return cls(manager.parent.parent, item["android_version"], int(item["index"]))
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            print(f"MuMu display unavailable for {serial}: {exc}", flush=True)
        return None
