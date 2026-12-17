"""Where the time of a by-round step goes.

LOOPED_STEP_PROFILE=<path> turns it on: every forward call of the model that runs by rounds writes one
JSON line to <path>.<pid>, with the host time spent in each named phase of the call and the time since
the previous call ended ("gap": vLLM's own work between two forwards, as this process sees it).

Without more, only the host clock is read: a phase that makes the host wait for the GPU (a blocking
copy, reading the exit flags) shows the wait, every other phase shows what the host itself did while
the GPU may still be busy with earlier work. LOOPED_STEP_PROFILE_SYNC=1 waits for the GPU at the end of
every phase, so a phase's time is the host's plus the GPU's for what the phase launched; the step is then
slower than a normal one (nothing overlaps).

LOOPED_SYNC_DEBUG=1 (with or without the profile) makes PyTorch warn, inside these forward calls, at
every operation that makes the host wait for the GPU.
"""
import json
import os
import time

import torch


class NoProfile:
    def begin(self, kind):
        pass

    def mark(self, name):
        pass

    def end(self, **extra):
        pass


class StepProfile:
    def __init__(self, path, device):
        self.file = open(f"{path}.{os.getpid()}", "a") if path else None
        self.device = device
        self.sync = os.environ.get("LOOPED_STEP_PROFILE_SYNC") == "1"
        self.sync_debug = os.environ.get("LOOPED_SYNC_DEBUG") in ("1", "2")   # 2: also outside the steps of the plugin
        self.debug_always = os.environ.get("LOOPED_SYNC_DEBUG") == "2"
        self.last_end = None
        self.record = None

    def clock(self):
        if self.sync:
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def begin(self, kind):
        if self.sync_debug:
            torch.cuda.set_sync_debug_mode("warn")
        now = self.clock()
        self.record = {"kind": kind, "gap": None if self.last_end is None else now - self.last_end, "phases": {}}
        self.start = self.last = now

    def mark(self, name):
        if self.record is None:
            return
        now = self.clock()
        phases = self.record["phases"]
        phases[name] = phases.get(name, 0.0) + now - self.last
        self.last = now

    def end(self, **extra):
        if self.record is None:
            return
        if self.sync_debug and not self.debug_always:
            torch.cuda.set_sync_debug_mode("default")
        now = self.clock()
        self.record.update(extra, total=now - self.start)
        if self.file is not None:
            self.file.write(json.dumps(self.record) + "\n")
            self.file.flush()
        self.record = None
        self.last_end = time.perf_counter()


def make_profile(device):
    path = os.environ.get("LOOPED_STEP_PROFILE")
    if path or os.environ.get("LOOPED_SYNC_DEBUG") in ("1", "2"):
        return StepProfile(path, device)
    return NoProfile()
