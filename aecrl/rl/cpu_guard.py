# -*- coding: utf-8 -*-
"""Secondary guard + check. The real fix is the CPU-only torch build in ~/aecrl/.venv.

Why: on the server the NVIDIA driver lock is stuck (nvidia-smi hangs in D state). CUDA_VISIBLE_DEVICES=""
is not enough with the CUDA build of torch: around manual_seed / the first Adam step it opens /dev/nvidiactl
and hangs uninterruptibly (observed 2026-11-27 18:36 and 18:40, wchan os_acquire_rwlock_write). Patching
torch.cuda below did NOT prevent it with the CUDA build; with torch 2.5.1+cpu no nvidia fd is ever opened.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch  # noqa: E402
import torch.cuda  # noqa: E402

torch.cuda._is_compiled = lambda: False
torch.cuda.is_available = lambda: False
torch.cuda.device_count = lambda: 0
torch.set_num_threads(int(os.environ.get("AECRL_THREADS", "2")))


def nvidia_fds():
    """Open file descriptors pointing at /dev/nvidia* (must stay empty)."""
    out = []
    if not os.path.isdir("/proc/self/fd"):   # Windows/macOS: no /proc and no /dev/nvidia* device files
        return out
    for fd in os.listdir("/proc/self/fd"):
        try:
            t = os.readlink("/proc/self/fd/" + fd)
        except OSError:
            continue
        if "nvidia" in t:
            out.append(t)
    return out
