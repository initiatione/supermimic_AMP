"""Optional CUDA substage timings. Read events only at the logging barrier."""
from collections import defaultdict
from contextlib import contextmanager

import torch


class StageTimer:
    def __init__(self):
        self.events = defaultdict(list)

    @contextmanager
    def measure(self, name):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.events[name].append((start, end))

    def flush(self, updates):
        metrics = {
            f'time_{name}_ms': sum(a.elapsed_time(b) for a, b in events) / updates
            for name, events in self.events.items()
        }
        self.events.clear()
        return metrics
