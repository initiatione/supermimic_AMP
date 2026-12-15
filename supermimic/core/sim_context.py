"""Compact per-env DR sim-context conditioning and action-scale extraction.

Follows official HybridRobotics/supermimic SimContext: reads only the active
domain-randomization channels (foot friction, base CoM offset, encoder bias)
and normalizes each column to [-1, 1] using its configured DR range.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
import torch
from torch import nn


_DEGENERATE_HALF_WIDTH = 1e-3
_ENTITY_IDS_ATTR = {"body": "body_ids", "site": "site_ids", "geom": "geom_ids"}


def _mean_scale(lo: float, hi: float) -> tuple[float, float]:
    if hi < lo:
        raise ValueError(f"Empty DR range: lo={lo}, hi={hi}")
    half = (hi - lo) / 2.0
    return (lo + hi) / 2.0, (half if half > _DEGENERATE_HALF_WIDTH else 1.0)


class SimContextSpec(ABC):
    name: str
    dim: int

    @abstractmethod
    def bind(self, env) -> list[tuple[float, float]]:
        ...

    @abstractmethod
    def read(self, env) -> torch.Tensor:
        ...

    @staticmethod
    def _global_entity_id(asset, entity_type: str, local_idx: int) -> int:
        return int(getattr(asset.indexing, _ENTITY_IDS_ATTR[entity_type])[local_idx].item())


class FootFrictionSpec(SimContextSpec):
    """Per-env tangential foot friction (1D, shared across foot geoms)."""

    name = "foot_friction"
    dim = 1

    def __init__(self) -> None:
        self._geom_idx: int | None = None

    def bind(self, env) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"FootFrictionSpec: no event '{self.name}' on env.cfg.events")
        params = event_cfg.params
        ranges = params["ranges"]
        asset_cfg = params["asset_cfg"]
        asset = env.scene[asset_cfg.name]
        pattern = asset_cfg.geom_names
        if isinstance(pattern, str):
            pat = re.compile(pattern)
            matches = [i for i, name in enumerate(asset.geom_names) if pat.match(name)]
        elif isinstance(pattern, (list, tuple)) and pattern:
            name_set = set(pattern)
            matches = [i for i, name in enumerate(asset.geom_names) if name in name_set]
        else:
            raise ValueError(f"FootFrictionSpec: '{self.name}' has empty geom_names")
        if not matches:
            raise ValueError(f"FootFrictionSpec: no geoms in '{asset_cfg.name}' match {pattern!r}")
        self._geom_idx = self._global_entity_id(asset, "geom", matches[0])
        r = ranges[0] if isinstance(ranges, dict) else ranges
        return [(float(r[0]), float(r[1]))]

    def read(self, env) -> torch.Tensor:
        if self._geom_idx is None:
            raise RuntimeError("FootFrictionSpec.read() called before bind()")
        raw = env.sim.model.geom_friction[:, self._geom_idx : self._geom_idx + 1, 0]
        return raw.expand(env.num_envs, 1)


class CoMOffsetSpec(SimContextSpec):
    """Per-env randomized body CoM offset (3D), centered on nominal body_ipos when additive."""

    name = "base_com"
    dim = 3

    def __init__(self) -> None:
        self._body_id: int | None = None

    def bind(self, env) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"CoMOffsetSpec: no event '{self.name}' on env.cfg.events")
        params = event_cfg.params
        ranges = params["ranges"]
        asset_cfg = params["asset_cfg"]
        if len(asset_cfg.body_names) != 1:
            raise ValueError(f"CoMOffsetSpec: expected 1 body_name, got {asset_cfg.body_names!r}")
        body_name = asset_cfg.body_names[0]
        asset = env.scene[asset_cfg.name]
        self._body_id = self._global_entity_id(asset, "body", list(asset.body_names).index(body_name))
        op = params.get("operation", "abs")
        nominal = [0.0, 0.0, 0.0]
        if op == "add" and hasattr(env.sim, "mj_model") and hasattr(env.sim.mj_model, "body_ipos"):
            nominal = [float(v) for v in env.sim.mj_model.body_ipos[self._body_id]]
        out = []
        for i in range(self.dim):
            lo, hi = ranges[i]
            out.append((nominal[i] + float(lo), nominal[i] + float(hi)))
        return out

    def read(self, env) -> torch.Tensor:
        if self._body_id is None:
            raise RuntimeError("CoMOffsetSpec.read() called before bind()")
        raw = env.sim.model.body_ipos[:, self._body_id, :]
        return raw.expand(env.num_envs, 3)


class EncoderBiasSpec(SimContextSpec):
    """Per-env joint encoder bias (J dims)."""

    name = "encoder_bias"
    dim = 0

    def __init__(self) -> None:
        self._asset_name: str | None = None

    def bind(self, env) -> list[tuple[float, float]]:
        event_cfg = env.cfg.events.get(self.name)
        if event_cfg is None:
            raise RuntimeError(f"EncoderBiasSpec: no event '{self.name}' on env.cfg.events")
        params = event_cfg.params
        asset_cfg = params["asset_cfg"]
        self._asset_name = asset_cfg.name
        self.dim = len(env.scene[self._asset_name].joint_names)
        lo, hi = params["bias_range"]
        return [(float(lo), float(hi))] * self.dim

    def read(self, env) -> torch.Tensor:
        if self._asset_name is None:
            raise RuntimeError("EncoderBiasSpec.read() called before bind()")
        raw = env.scene[self._asset_name].data.encoder_bias
        return raw.expand(env.num_envs, self.dim)


class SimContext(nn.Module):
    """Compact normalized DR context vector matching official SuperMimic."""

    def __init__(self, specs: list[SimContextSpec], ranges: list[tuple[float, float]]):
        super().__init__()
        self.specs = list(specs)
        stats = [_mean_scale(lo, hi) for lo, hi in ranges]
        self.register_buffer("mean", torch.tensor([m for m, _ in stats], dtype=torch.float32))
        self.register_buffer("scale", torch.tensor([s for _, s in stats], dtype=torch.float32))

    @classmethod
    def from_env(cls, env) -> "SimContext":
        candidates: tuple[type[SimContextSpec], ...] = (
            FootFrictionSpec,
            CoMOffsetSpec,
            EncoderBiasSpec,
        )
        specs = [c() for c in candidates if c.name in env.cfg.events]
        if not specs:
            raise RuntimeError(
                "No compact sim_ctx specs found in env.cfg.events "
                "(expected at least one of foot_friction, base_com, encoder_bias)."
            )
        ranges = [r for s in specs for r in s.bind(env)]
        return cls(specs, ranges).to(env.device)

    @property
    def output_dim(self) -> int:
        return sum(spec.dim for spec in self.specs)

    @property
    def schema(self) -> dict[str, int]:
        return {spec.name: spec.dim for spec in self.specs}

    def find(self, name: str) -> slice | None:
        """Column slice for a named DR spec, or None if not active."""
        offset = 0
        for spec in self.specs:
            if spec.name == name:
                return slice(offset, offset + spec.dim)
            offset += spec.dim
        return None

    def denormalize(self, ctx: torch.Tensor, columns: slice) -> torch.Tensor:
        """Map normalized [-1, 1] context columns back to physical units."""
        return ctx[..., columns] * self.scale[columns] + self.mean[columns]

    def read(self, env) -> torch.Tensor:
        raw = torch.cat([s.read(env).float() for s in self.specs], dim=-1)
        return ((raw - self.mean) / self.scale).clone()


def extract_action_scale_offset(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract 1D (action_dim,) scale and offset buffers from env.action_manager."""
    action_manager = env.action_manager
    term = action_manager.get_term(action_manager.active_terms[0])
    dim = int(action_manager.total_action_dim)
    device = env.device
    raw_scale = getattr(term, "_scale", getattr(term, "scale", 1.0))
    raw_offset = getattr(term, "_offset", getattr(term, "offset", 0.0))

    if torch.is_tensor(raw_scale):
        scale = raw_scale[0] if raw_scale.ndim > 1 else raw_scale
        scale = scale.to(device=device, dtype=torch.float32).reshape(-1).clone()
    else:
        scale = torch.full((dim,), float(raw_scale), device=device, dtype=torch.float32)

    if torch.is_tensor(raw_offset):
        offset = raw_offset[0] if raw_offset.ndim > 1 else raw_offset
        offset = offset.to(device=device, dtype=torch.float32).reshape(-1).clone()
    else:
        offset = torch.full((dim,), float(raw_offset), device=device, dtype=torch.float32)

    if scale.numel() != dim or offset.numel() != dim:
        raise ValueError(f"Action scale/offset mismatch: dim={dim}, scale={scale.shape}, offset={offset.shape}")
    return scale, offset
