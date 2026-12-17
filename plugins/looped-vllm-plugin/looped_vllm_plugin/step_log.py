"""What every engine step computed, for measurements: calls of the layer stack, rows in them, and how many rows read a
history of K/V in which loop. The last part is only known on the GPU (which rows have exited, which are empty), so the
calls add it up there, inside their CUDA graphs, and the host reads nothing until `take` is called.

Worker.looped_log() (patched in by the plugin, see __init__.register) returns the log since the last call.
"""
import torch

STEPS = 1 << 14


class StepLog:
    def __init__(self, loop_state):
        self.ls = loop_state
        self.steps = []
        size = loop_state.total_loops + 1
        self.counts = torch.zeros(size, dtype=torch.int64, device=loop_state.device)     # reading rows by loop; histories read
        self.before = torch.zeros((STEPS + 1, size), dtype=torch.int64, device=loop_state.device)   # counts when step i began

    def count(self, loop, reading, groups=None):
        """Part of a call (captured in its graph). loop: the loop of every row; reading: does the row read a history;
        groups: how many histories are read, if rows share reads (None: one per reading row)."""
        self.counts[:-1].index_add_(0, loop.clamp(0, self.ls.total_loops - 1), reading.to(torch.int64))
        self.counts[-1:] += (reading if groups is None else groups).sum()

    def begin(self, requests, prompt_tokens):
        if len(self.steps) < STEPS:
            self.before[len(self.steps)] = self.counts
            self.steps.append(dict(requests=int(requests), prompt_tokens=int(prompt_tokens), passes=0, rows=0))

    def calls(self, rows):
        """rows: number of rows of each call since `begin`."""
        if self.steps:
            self.steps[-1]["passes"] += len(rows)
            self.steps[-1]["rows"] += int(sum(rows))

    def take(self):
        n = len(self.steps)
        self.before[n] = self.counts
        delta = (self.before[1 : n + 1] - self.before[:n]).cpu().tolist()
        out = [dict(step, alive=d[:-1], groups=d[-1]) for step, d in zip(self.steps, delta)]
        self.steps = []
        return out


def looped_log(worker):
    from .loop_state import LoopedModelState

    return LoopedModelState.current.step_log.take()
