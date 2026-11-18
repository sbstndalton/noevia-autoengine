"""Physics ceilings (crit-style roofline) for decode and prefill of a placement.

Decode (one sequence) is memory-bound: every token reads the weights it touches once. With layer
split the cards run one after another, so per-token time is the SUM over tiers:

    t_tok = sum_gpu(bytes_on_gpu_i / bw_gpu_i) + bytes_cpu_experts / bw_ram + bytes_nvme_miss / bw_nvme
            + kv_bytes_read(ctx) / bw_of_kv_tier

Prefill is compute-bound on the GPU, except that CPU-resident experts are streamed to the GPU over
PCIe once per ubatch (llama.cpp op offload), so

    t_ubatch = 2 * active_params * ubatch / flops + bytes_cpu_experts_total / pcie_h2d(gpu0)

The planner multiplies a ceiling by a learned efficiency (measured / ceiling) per engine class to
predict t/s; the ceiling itself never uses fitted numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .model import ModelProfile
from .probe import Hardware

GB = 1e9


@dataclass
class Placement:
    """Bytes per tier. gpu_bytes[i] = weights resident on GPU i; cpu_expert_bytes = routed expert
    weights computed on the CPU from RAM (page cache); nvme_expert_bytes = the part of those that
    does not fit the RAM budget and is re-read from NVMe; kv_tier: 'gpu' | 'ram'."""
    gpu_bytes: list[int]
    gpu_expert_bytes: list[int]
    cpu_expert_bytes: int = 0
    nvme_expert_bytes: int = 0
    kv_tier: str = "gpu"
    kv_bytes: int = 0
    kv_gpu_split: list[float] = field(default_factory=list)
    parallel: bool = False          # tensor split: the cards read their shares at the same time
    gpu_unread_bytes: list[int] = field(default_factory=list)   # resident, not read per token (MTP block)

    @property
    def total_gpu(self) -> int:
        return sum(self.gpu_bytes)


@dataclass
class Ceiling:
    decode_tps: float
    prefill_tps: float
    decode_ms_by_tier: dict
    bound: str


def decode_ceiling(m: ModelProfile, hw: Hardware, pl: Placement, ctx_fill: int = 0,
                   kv_bytes_per_elem: float = 2.0) -> tuple[float, dict]:
    frac = m.expert_fraction_used
    ms: dict[str, float] = {}
    for i, (b, eb) in enumerate(zip(pl.gpu_bytes, pl.gpu_expert_bytes)):
        if i >= len(hw.gpus):
            continue         # a device the hardware document does not have: placement already fails the fit
        g = hw.gpus[i]
        bw = (g.mem_bw_meas_gbs or g.mem_bw_gbs) * GB
        unread = pl.gpu_unread_bytes[i] if i < len(pl.gpu_unread_bytes) else 0
        read = (b - eb - unread) + eb * frac
        ms[f"gpu{i}"] = read / bw * 1e3
    have = [i for i in range(len(pl.gpu_bytes)) if f"gpu{i}" in ms]
    if pl.parallel and len(pl.gpu_bytes) > 1 and have:
        slowest = max(ms[f"gpu{i}"] for i in have)
        for i in have:
            ms[f"gpu{i}"] = slowest / len(pl.gpu_bytes)     # sum over tiers == the slowest card
    ram_read = pl.cpu_expert_bytes * frac
    if ram_read:
        ms["ram"] = ram_read / (hw.ram_bw_gbs * GB) * 1e3
    if pl.nvme_expert_bytes:
        # misses are random expert reads; assume the routed fraction misses (pessimistic upper bound
        # on traffic, optimistic on bandwidth): measured NVMe rate is the real limit
        ms["nvme"] = pl.nvme_expert_bytes * frac / (hw.nvme_gbs * GB) * 1e3
    if ctx_fill:
        kvb = m.kv_bytes(ctx_fill, kv_bytes_per_elem)
        if pl.kv_tier == "ram":
            # KV in host RAM is read by the GPU over PCIe every token (llama.cpp --no-kv-offload computes
            # attention on the CPU instead; both are RAM-bandwidth or PCIe bound)
            ms["kv"] = kvb / (min(hw.ram_bw_gbs, hw.gpus[0].h2d_gbs) * GB) * 1e3
        else:
            g = hw.gpus[0]
            ms["kv"] = kvb / ((g.mem_bw_meas_gbs or g.mem_bw_gbs) * GB) * 1e3
            if pl.parallel:
                ms["kv"] /= len(pl.gpu_bytes)
    total = sum(ms.values())
    return (1e3 / total if total else 0.0), ms


def prefill_ceiling(m: ModelProfile, hw: Hardware, pl: Placement, ubatch: int = 1024) -> float:
    # layer split: the ubatch passes the cards in turn, so the effective rate is the active cards'
    # flops weighted by their share of the weights; for one card it is just that card
    tot = sum(b for b in pl.gpu_bytes if b) or 1
    t_compute = 0.0
    for g, b in zip(hw.gpus, pl.gpu_bytes):
        if b:
            t_compute += 2 * m.active_params * ubatch * (b / tot) / (g.fp16_tflops * 1e12)
    if pl.parallel:
        t_compute /= max(1, sum(1 for b in pl.gpu_bytes if b))
    t_stream = 0.0
    if pl.cpu_expert_bytes or pl.nvme_expert_bytes:
        t_stream = (pl.cpu_expert_bytes + pl.nvme_expert_bytes) / (hw.gpus[0].h2d_gbs * GB)
        if pl.nvme_expert_bytes:
            t_stream += pl.nvme_expert_bytes / (hw.nvme_gbs * GB)
    t = t_compute + t_stream
    return ubatch / t if t else 0.0


def ceiling(m: ModelProfile, hw: Hardware, pl: Placement, ctx_fill: int = 0, ubatch: int = 1024,
            kv_bytes_per_elem: float = 2.0) -> Ceiling:
    d, ms = decode_ceiling(m, hw, pl, ctx_fill, kv_bytes_per_elem)
    p = prefill_ceiling(m, hw, pl, ubatch)
    bound = max(ms, key=ms.get) if ms else "none"
    return Ceiling(decode_tps=d, prefill_tps=p, decode_ms_by_tier=ms, bound=bound)
