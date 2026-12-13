from __future__ import annotations

from dataclasses import dataclass

# Snapshot from Modal's public pricing page, verified 2026-11-26. Runtime is an estimate,
# not a billing cap; reports keep actual execution metrics separate.
GPU_PER_SECOND_USD = {"A100-80GB": 0.000694, "L4": 0.000222}
CPU_CORE_SECOND_USD = 0.0000131
MEMORY_GIB_SECOND_USD = 0.00000222


@dataclass(frozen=True)
class Estimate:
    gpu: float
    cpu: float
    memory: float
    storage: float
    external: float

    @property
    def total(self) -> float:
        return self.gpu + self.cpu + self.memory + self.storage + self.external


def estimate_economy(scene_count: int) -> Estimate:
    # Conservative planning assumptions: one 180s cold start/model load and 25s per image,
    # 8 CPU minutes at 2 cores, and 8 GiB CPU memory. Storage is below the included 1 TiB.
    gpu_seconds = 180 + (scene_count + 8) * 25
    cpu_seconds = 8 * 60
    return Estimate(gpu=gpu_seconds * GPU_PER_SECOND_USD["A100-80GB"],
                    cpu=cpu_seconds * 2 * CPU_CORE_SECOND_USD,
                    memory=cpu_seconds * 8 * MEMORY_GIB_SECOND_USD,
                    storage=0.0, external=0.0)


def estimate_mode(scene_count: int, mode: str) -> Estimate:
    base = estimate_economy(scene_count)
    if mode in {"economy", "custom"}:
        return base
    if mode == "balanced":
        return Estimate(gpu=base.gpu * 1.35, cpu=base.cpu, memory=base.memory * 1.15,
                        storage=base.storage, external=0.0)
    if mode == "premium":
        return Estimate(gpu=base.gpu * 2.5, cpu=base.cpu * 1.2, memory=base.memory * 1.5,
                        storage=base.storage, external=0.0)
    raise ValueError("mode must be economy, balanced, premium, or custom")
