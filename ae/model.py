"""Model profile: what a GGUF costs per token, derived only from its metadata and tensor table.

Tensor classes (by name, llama.cpp naming):
  embed    token_embd.*            (one row read per token; llama.cpp keeps it in host RAM)
  output   output.weight           (read fully per token)
  attn     blk.N.attn_* / ssm_* / time_mix_* and norms (always read)
  dense    blk.N.ffn_{gate,up,down}.weight (dense FFN, always read)
  shexp    blk.N.ffn_*_shexp / ffn_gate_inp (shared expert + router, always read)
  experts  blk.N.ffn_*_exps        (routed experts; n_used/n_expert of the bytes read per token)
  mtp      blk.N.* for N >= block_count - nextn_predict_layers (MTP / NextN head, used only with speculation)
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field, asdict

from .gguf import GGUF, read_gguf

GiB = 1 << 30
_BLK = re.compile(r"^blk\.(\d+)\.(.+)$")


def classify(name: str, mtp_from: int | None) -> tuple[str, int | None]:
    if name.startswith(("token_embd", "per_layer_token_embd")):
        return "embed", None            # lookup tables: one row per token, kept on the host / mmapped
    if name.startswith("output") or name.startswith("rope_") or name.startswith("per_layer"):
        return "output", None
    m = _BLK.match(name)
    if not m:
        return ("mtp", None) if name.startswith(("nextn", "mtp")) else ("output", None)
    layer, rest = int(m.group(1)), m.group(2)
    if mtp_from is not None and layer >= mtp_from:
        return "mtp", layer
    if "_exps" in rest:
        return "experts", layer
    if "_shexp" in rest or rest.startswith("ffn_gate_inp") or "exp_probs" in rest:
        return "shexp", layer
    if rest.startswith(("ffn_gate", "ffn_up", "ffn_down")):
        return "dense", layer
    return "attn", layer


@dataclass
class ModelProfile:
    path: str
    name: str
    arch: str
    file_bytes: int
    n_layers: int                  # transformer blocks excluding MTP/NextN blocks
    n_mtp_layers: int
    n_params: int
    n_expert: int
    n_expert_used: int
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim_k: int
    head_dim_v: int
    ctx_train: int
    kv_layers: int                 # layers holding a full-attention KV cache
    swa_layers: int                # sliding-window layers (KV capped at the window)
    swa_window: int
    mla_kv_dim: int                # >0 for MLA (compressed KV per layer, elements)
    bytes_by_class: dict = field(default_factory=dict)
    params_by_class: dict = field(default_factory=dict)
    kv_elems_per_layer: dict = field(default_factory=dict)       # layer -> [K+V elements per token, is_swa]
    tied_output: bool = False
    expert_bytes_per_layer: dict = field(default_factory=dict)   # layer -> routed expert bytes
    layer_bytes: dict = field(default_factory=dict)              # layer -> all non-MTP bytes of that block
    quant_mix: dict = field(default_factory=dict)                # ggml type -> bytes
    fingerprint: str = ""
    recurrent_state_bytes: int = 0  # one sequence's recurrent state = the bytes of one context checkpoint (0: no recurrent layers)
    n_embd_out: int = 0             # width of the hidden row an MTP head carries between steps (n_embd x hyper-connections)

    @property
    def geometry(self) -> str:
        """Same architecture and size (e.g. two quant copies of one model) share speed priors."""
        return f"{self.arch}:{self.n_layers}:{self.n_expert}:{round(self.n_params / 1e8)}"

    @property
    def is_moe(self) -> bool:
        return self.n_expert > 1 and self.bytes_by_class.get("experts", 0) > 0

    @property
    def has_mtp(self) -> bool:
        return self.n_mtp_layers > 0

    @property
    def weight_bytes(self) -> int:
        return sum(self.bytes_by_class.values())

    @property
    def gpu_static_bytes(self) -> int:
        """Bytes a GPU must hold for full offload minus routed experts (token_embd stays on host)."""
        b = self.bytes_by_class
        out = b.get("embed", 0) if self.tied_output else b.get("output", 0)
        return b.get("attn", 0) + b.get("dense", 0) + b.get("shexp", 0) + out

    @property
    def expert_fraction_used(self) -> float:
        return (self.n_expert_used / self.n_expert) if self.is_moe else 1.0

    @property
    def decode_bytes_per_token(self) -> int:
        """Weight bytes touched per decoded token (no MTP, ignoring the single embedding row)."""
        return int(self.gpu_static_bytes + self.bytes_by_class.get("experts", 0) * self.expert_fraction_used)

    @property
    def active_params(self) -> int:
        p = self.params_by_class
        n = sum(v for k, v in p.items() if k not in ("embed", "mtp", "experts"))
        if self.tied_output:
            n += p.get("embed", 0)
        return int(n + p.get("experts", 0) * self.expert_fraction_used)

    def kv_bytes(self, ctx: int, bytes_per_elem: float = 2.0) -> int:
        """KV cache bytes for one sequence of ctx tokens (f16 = 2 bytes, q8_0 = 34/32, q4_0 = 18/32)."""
        if self.mla_kv_dim:
            per_tok = self.kv_layers * self.mla_kv_dim * bytes_per_elem
            return int(per_tok * ctx)
        if self.kv_elems_per_layer:
            tot = 0.0
            for elems, is_swa in self.kv_elems_per_layer.values():
                tot += elems * bytes_per_elem * (min(ctx, self.swa_window) if is_swa and self.swa_window else ctx)
            return int(tot)
        per_layer_tok = self.n_head_kv * (self.head_dim_k + self.head_dim_v) * bytes_per_elem
        return int(self.kv_layers * per_layer_tok * ctx)

    def kv_bytes_per_token(self, bytes_per_elem: float = 2.0) -> int:
        """Marginal KV bytes per extra context token (SWA layers are capped, so they do not grow)."""
        if self.mla_kv_dim or not self.kv_elems_per_layer:
            return self.kv_bytes(1, bytes_per_elem)
        return int(sum(e * bytes_per_elem for e, swa in self.kv_elems_per_layer.values() if not swa))

    def to_dict(self) -> dict:
        return asdict(self)


def _first(v, default=0):
    if isinstance(v, list):
        nz = [x for x in v if x]
        return max(nz) if nz else default
    return v if v is not None else default


def model_fingerprint(g: GGUF) -> str:
    """Identity of the weights without hashing tens of GB: sizes + tensor table + selected metadata."""
    h = hashlib.sha256()
    for p in g.paths:
        h.update(f"{os.path.basename(p)}:{os.path.getsize(p)};".encode())
    for t in g.tensors:
        h.update(f"{t.name}:{t.shape}:{t.ggml_type}:{t.offset};".encode())
    for k in ("general.architecture", "general.name", "general.file_type", "general.quantized_by"):
        h.update(f"{k}={g.kv.get(k)};".encode())
    return h.hexdigest()[:16]


def profile_from_gguf(g: GGUF, name: str | None = None) -> ModelProfile:
    n_blocks = int(g.get("block_count", 0))
    n_mtp = int(g.get("nextn_predict_layers", 0) or 0)
    mtp_from = n_blocks - n_mtp if n_mtp else None
    bytes_by_class: dict[str, int] = {}
    exp_layer: dict[int, int] = {}
    layer_bytes: dict[int, int] = {}
    quant: dict[str, int] = {}
    n_params = 0
    params_by_class: dict[str, int] = {}
    k_dim: dict[int, int] = {}
    v_dim: dict[int, int] = {}
    attn_k_layers: set[int] = set()
    mla_layers: set[int] = set()
    recr_layers: set[int] = set()
    for t in g.tensors:
        cls, layer = classify(t.name, mtp_from)
        bytes_by_class[cls] = bytes_by_class.get(cls, 0) + t.nbytes
        quant[t.type_name] = quant.get(t.type_name, 0) + t.nbytes
        params_by_class[cls] = params_by_class.get(cls, 0) + t.n_elements
        if cls != "mtp":
            n_params += t.n_elements
        if layer is not None and cls != "mtp":
            layer_bytes[layer] = layer_bytes.get(layer, 0) + t.nbytes
            if cls == "experts":
                exp_layer[layer] = exp_layer.get(layer, 0) + t.nbytes
            rest = t.name.split(".", 2)[2]
            if rest == "attn_k.weight":
                attn_k_layers.add(layer)
                k_dim[layer] = t.shape[1] if len(t.shape) > 1 else t.shape[0]
            elif rest == "attn_v.weight":
                v_dim[layer] = t.shape[1] if len(t.shape) > 1 else t.shape[0]
            if rest.startswith("attn_kv_a_mqa"):
                mla_layers.add(layer)
            if rest == "ssm_conv1d.weight":
                recr_layers.add(layer)
    n_layers = n_blocks - n_mtp
    n_head = int(_first(g.get("attention.head_count", 0)))
    n_head_kv = int(_first(g.get("attention.head_count_kv", n_head))) or n_head
    n_embd = int(g.get("embedding_length", 0))
    hd = n_embd // n_head if n_head else 0
    hk = int(g.get("attention.key_length", hd) or hd)
    hv = int(g.get("attention.value_length", hd) or hd)
    window = int(g.get("attention.sliding_window", 0) or 0)
    kv_layers = len(attn_k_layers - mla_layers) or (n_layers if not mla_layers else 0)
    swa_layers = 0
    pattern = g.get("attention.sliding_window_pattern")
    if window and isinstance(pattern, list) and len(pattern) >= n_layers:
        swa_layers = sum(1 for i in range(n_layers) if pattern[i] and i in attn_k_layers)
    elif window and isinstance(pattern, int) and pattern > 1:
        swa_layers = sum(1 for i in range(n_layers) if (i + 1) % pattern and i in attn_k_layers)
    kv_layers -= swa_layers
    swa_set = set()
    if window and isinstance(pattern, list):
        swa_set = {i for i in range(min(n_layers, len(pattern))) if pattern[i]}
    elif window and isinstance(pattern, int) and pattern > 1:
        swa_set = {i for i in range(n_layers) if (i + 1) % pattern}
    kv_elems = {i: [k_dim[i] + v_dim.get(i, k_dim[i]), i in swa_set] for i in sorted(k_dim) if i not in mla_layers}
    mla_dim = 0
    if mla_layers:
        mla_dim = int(g.get("attention.kv_lora_rank", 512)) + int(g.get("rope.dimension_count", 64))
        kv_layers = len(mla_layers)
    hc = int(g.get("hyper_connection.count", 0) or 0)
    return ModelProfile(
        path=g.paths[0], name=name or str(g.kv.get("general.name") or os.path.basename(g.paths[0])),
        arch=g.arch, file_bytes=g.file_bytes, n_layers=n_layers, n_mtp_layers=n_mtp, n_params=n_params,
        n_expert=int(g.get("expert_count", 0) or 0), n_expert_used=int(g.get("expert_used_count", 0) or 0),
        n_embd=n_embd, n_head=n_head, n_head_kv=n_head_kv, head_dim_k=hk, head_dim_v=hv,
        ctx_train=int(g.get("context_length", 0) or 0), kv_layers=kv_layers, swa_layers=swa_layers,
        swa_window=window, mla_kv_dim=mla_dim, bytes_by_class=bytes_by_class,
        params_by_class=params_by_class, kv_elems_per_layer=kv_elems,
        tied_output=not any(t.name == "output.weight" for t in g.tensors),
        expert_bytes_per_layer=exp_layer, layer_bytes=layer_bytes, quant_mix=quant,
        fingerprint=model_fingerprint(g), recurrent_state_bytes=recurrent_state_bytes(g, len(recr_layers), n_embd),
        n_embd_out=n_embd * hc if hc > 1 else n_embd)


def recurrent_state_bytes(g: GGUF, n_recr: int, n_embd: int) -> int:
    """f32 recurrent rows of one sequence, as llama.cpp allocates them (llama-hparams.cpp n_embd_r / n_embd_s /
    ple_conv_state): per delta-net / Mamba layer (d_conv - 1) x (d_inner + 2 x n_group x d_state) conv history plus
    d_state x d_inner state, and the PLE conv history row of each PLE layer. Flash-Next IQ3_XXS: 36 layers x 817,152 +
    92,160 floats = 112.57 MiB (server log: R 4.22 + S 108.00 + P 0.35 MiB per rs_seq)."""
    if not n_recr:
        return 0
    def gi(k):
        return int(g.get(k, 0) or 0)
    d_conv, d_inner, d_state, n_group = gi("ssm.conv_kernel"), gi("ssm.inner_size"), gi("ssm.state_size"), gi("ssm.group_count")
    per_layer = max(d_conv - 1, 0) * (d_inner + 2 * n_group * d_state) + d_state * d_inner
    ple_layers = g.get("ple.layers") or []
    ple_k, ngram, heads = gi("ple.conv_kernel"), gi("ple.ngram_size"), gi("ple.heads_per_ngram")
    ple = (ple_k - 1) * ngram * gi("hyper_connection.count") * n_embd if ple_k and (ngram - 1) * heads else 0
    n_ple = len(ple_layers) if isinstance(ple_layers, list) else 1
    return 4 * (n_recr * per_layer + n_ple * ple)


def load_profile(path: str, name: str | None = None) -> ModelProfile:
    return profile_from_gguf(read_gguf(path), name)
