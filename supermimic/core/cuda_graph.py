"""Optional CUDA Graph capture wrapper modeled after official SuperMimic CapturedUpdate."""
from __future__ import annotations

import functools
from collections.abc import Callable, Iterable
import torch
from torch import nn


def graph_state(modules: Iterable[nn.Module], optimizers: Iterable) -> list[torch.Tensor]:
    """Collect tensor pointers read by a captured update (params, buffers, opt state, tensor LRs)."""
    state: list[torch.Tensor] = []
    for module in modules:
        state.extend(module.parameters())
        state.extend(module.buffers())
    for opt in optimizers:
        children = getattr(opt, "optimizers", [opt])
        for child in children:
            for s in child.state.values():
                for t in s.values():
                    if torch.is_tensor(t):
                        state.append(t)
            for group in child.param_groups:
                if torch.is_tensor(group.get("lr")):
                    state.append(group["lr"])
    return state


def _identity(state: list[torch.Tensor]) -> list[int]:
    return [x.data_ptr() for x in state]


@functools.cache
def _capture_stream(device: torch.device):
    return torch.cuda.Stream(device)


def _clone_tree(obj):
    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_tree(v) for v in obj)
    return obj


def _copy_tree_(dst, src) -> None:
    if torch.is_tensor(dst):
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k in dst:
            _copy_tree_(dst[k], src[k])
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src, strict=True):
            _copy_tree_(d, s)


class CapturedUpdate:
    """Runs ``fn`` eagerly for ``warmup`` calls, then captures and replays a CUDA Graph.

    Falls back transparently to eager execution on CPU tensors.
    """

    def __init__(
        self,
        fn: Callable,
        state: Callable[[], list[torch.Tensor]],
        warmup: int = 3,
    ):
        self._fn = fn
        self._state = state
        self._warmup = warmup
        self._inputs = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._identity: list[int] = []
        self._outputs = None
        self._disabled = False

    @property
    def captured(self):
        return self._graph is not None

    def __call__(self, inputs):
        if self._disabled:
            return self._fn(inputs)
        state = self._state()
        if not state or not state[0].is_cuda:
            return self._fn(inputs)
        device = state[0].device
        with torch.cuda.device(device):
            stream = _capture_stream(device)
            if self._inputs is None:
                self._inputs = _clone_tree(inputs)
            else:
                _copy_tree_(self._inputs, inputs)
            if self._warmup > 0:
                self._warmup -= 1
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    outputs = self._fn(self._inputs)
                torch.cuda.current_stream().wait_stream(stream)
                return outputs
            if self._graph is None:
                torch.cuda.synchronize(device)
                # PartyMimic releases the eager warmup pool before reserving
                # private graph pools. Warp also needs free memory at replay.
                torch.cuda.empty_cache()
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph, stream=stream):
                        self._outputs = self._fn(self._inputs)
                except Exception as err:  # capture-unsafe op (host sync / pageable copy)
                    self._disabled = True
                    self._graph = None
                    torch.cuda.synchronize(device)
                    print(f'[CapturedUpdate] CUDA graph capture failed ({type(err).__name__}: '
                          f'{str(err).splitlines()[0]}); falling back to eager execution.', flush=True)
                    return self._fn(inputs)
                self._graph = graph
                self._identity = _identity(self._state())
            elif _identity(state) != self._identity:
                raise RuntimeError("A captured CUDA graph tensor moved or was reallocated")
            self._graph.replay()
            return self._outputs
