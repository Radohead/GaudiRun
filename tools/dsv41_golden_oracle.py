#!/usr/bin/env python3
"""
Exact CPU Golden Oracle for DeepSeek-V4.1-Flash (pure PyTorch reference math matching
/mnt/dsv41/DeepSeek-V4.1-Flash/inference/{model.py, engram.py, kernel.py}).

Streams one safetensors layer shard at a time so peak host RAM stays < 12 GiB while
producing 100% bit-faithful per-layer reference tensors, final logits, greedy tokens,
and the exact engram_meta.bin (compressed token map, primes, offsets, multipliers) for C++.
"""
import argparse
import concurrent.futures
import json
import math
import os
import struct
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_FP4_BYTE_LUT = torch.stack(
    [FP4_LUT[torch.arange(256) & 0x0F], FP4_LUT[(torch.arange(256) >> 4) & 0x0F]],
    dim=-1,
).contiguous()  # [256, 2] float32


def e8m0_to_f32(u8: torch.Tensor) -> torch.Tensor:
    # OCP E8M0: 2^(u8 - 127), exact via IEEE754 float32 exponent shift
    bits = u8.to(torch.int32) << 23
    return bits.view(torch.float32)


def e4m3fn_to_f32(u8: torch.Tensor) -> torch.Tensor:
    # Exact OCP float8_e4m3fn -> float32 table (handles exp==15 finite values 256..448!)
    return _E4M3FN_LUT[u8.to(torch.int64)]


def _build_e4m3fn_lut() -> torch.Tensor:
    vals = []
    for code in range(256):
        s = -1.0 if (code & 0x80) else 1.0
        e = (code >> 3) & 0x0F
        m = code & 0x07
        if e == 15 and m == 7:
            vals.append(float("nan"))
        elif e == 0:
            vals.append(s * (m / 8.0) * (2.0 ** -6))
        else:
            vals.append(s * (1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return torch.tensor(vals, dtype=torch.float32)


_E4M3FN_LUT = _build_e4m3fn_lut()


def dequant_fp8_block32(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    # w_u8: [N, K] uint8 (E4M3FN), s_u8: [N/32, K/32] uint8 (E8M0) -> float32 [N, K]
    N, K = w_u8.shape
    w = e4m3fn_to_f32(w_u8).view(N // 32, 32, K // 32, 32)
    s = e8m0_to_f32(s_u8).view(N // 32, 1, K // 32, 1)
    return (w * s).reshape(N, K)


def dequant_fp4_block32(w_i8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    # w_i8: [N, K/2] int8 (2 E2M1 per byte, low=even, high=odd), s_u8: [N, K/32] E8M0
    N, Kh = w_i8.shape
    K = Kh * 2
    w = _FP4_BYTE_LUT[w_i8.view(torch.uint8).int()].view(N, K // 32, 32)
    s = e8m0_to_f32(s_u8).unsqueeze(-1)
    return (w * s).reshape(N, K)


def act_quant_fp8_block32_sim(x_bf16: torch.Tensor) -> torch.Tensor:
    # Exact match to kernel.py act_quant(x, block_size=32, scale_fmt="ue8m0", scale_dtype=e8m0, inplace=True)
    orig = x_bf16.shape
    N = orig[-1]
    z = x_bf16.float().reshape(-1, N // 32, 32)
    amax = z.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    # fast_round_scale: pow2(ceil(log2(amax / 448.0)))
    raw = amax / 448.0
    bits = raw.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127
    man = bits & ((1 << 23) - 1)
    exp = exp + (man != 0).to(torch.int32)
    scale = ((exp + 127).clamp(1, 254) << 23).view(torch.float32)
    q = (z / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).to(torch.bfloat16).reshape(orig)


def act_quant_fp4_sim(x_bf16: torch.Tensor, block_size: int, use_e4m3_scale: bool) -> torch.Tensor:
    # Exact match to kernel.py fp4_act_quant(..., inplace=True)
    orig = x_bf16.shape
    N = orig[-1]
    z = x_bf16.float().reshape(-1, N // block_size, block_size)
    amax = z.abs().amax(dim=-1, keepdim=True)
    if use_e4m3_scale:
        amax = amax.clamp(min=6.0 * (2.0 ** -9))
        scale = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp(min=6.0 * (2.0 ** -126))
        raw = amax / 6.0
        bits = raw.view(torch.int32)
        exp = ((bits >> 23) & 0xFF) - 127
        man = bits & ((1 << 23) - 1)
        exp = exp + (man != 0).to(torch.int32)
        scale = ((exp + 127).clamp(1, 254) << 23).view(torch.float32)
    q_in = (z / scale).clamp(-6.0, 6.0)
    # Nearest E2M1 value (round ties to even)
    pos_vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    sign = torch.where(q_in < 0, -1.0, 1.0)
    aq = q_in.abs().unsqueeze(-1)
    diff = (aq - pos_vals).abs()
    # Tie-breaking to even index: add tiny bias to odd indices
    tie_bias = torch.tensor([0, 1e-7, 0, 1e-7, 0, 1e-7, 0, 1e-7], dtype=torch.float32)
    idx = (diff + tie_bias).argmin(dim=-1)
    q_val = sign * pos_vals[idx]
    return (q_val * scale).to(torch.bfloat16).reshape(orig)


_USE_BF16_ACT = False
_GEMM_F64 = False


def _linear_ref(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Reference linear op honoring --gemm-f64 for rounding noise-floor calibration (Y6)."""
    if _GEMM_F64:
        return F.linear(x.to(torch.float64), w.to(torch.float64)).to(torch.float32)
    return F.linear(x, w)


def fp8_linear(x: torch.Tensor, w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    # Matches model.py (FP8 act) or direct BF16-act TPC GEMV (--bf16-act)
    xq = x.float() if _USE_BF16_ACT else act_quant_fp8_block32_sim(x).float()
    wf = dequant_fp8_block32(w_u8, s_u8)
    return _linear_ref(xq, wf).to(torch.bfloat16)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (w.float() * (xf * r)).to(x.dtype)


def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    y = x.clone()
    xc = torch.view_as_complex(y.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    out = torch.view_as_real(xc * fc).flatten(-2)
    return out.to(x.dtype)


def hc_split_sinkhorn_cpu(mixes, hc_scale, hc_base, hc_mult=4, iters=20, eps=1e-6):
    # mixes: [B, S, 24]
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = mixes[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)) * hc_scale[2] + hc_base[2 * hc_mult :].view(hc_mult, hc_mult)
    comb = F.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn_cpu(q, kv, attn_sink, topk_idxs, scale):
    # q: [1, S, 64, 512], kv: [1, N, 512], attn_sink: [64], topk_idxs: [1, S, K]
    B, S, H, D = q.shape
    qf = q[0].float()   # [S, 64, 512]
    kvf = kv[0].float() # [N, 512]
    idxs = topk_idxs[0] # [S, K]
    sink_f = attn_sink.float().unsqueeze(-1)
    out = torch.zeros(S, H, D, dtype=torch.float32)

    def _run_range(s0: int, s1: int):
        for s in range(s0, s1):
            valid = idxs[s] >= 0
            v_idx = idxs[s][valid].long()
            if v_idx.numel() == 0:
                continue
            k_sel = kvf[v_idx]  # [M, 512]
            scores = (qf[s] @ k_sel.T) * scale  # [64, M]
            m = scores.max(dim=-1, keepdim=True).values.clamp(min=-1e30)
            p = torch.exp(scores - m)
            denom = p.sum(dim=-1, keepdim=True) + torch.exp(sink_f - m)
            out[s] = (p @ k_sel) / denom

    if S > 32:
        chunk = max(1, (S + 15) // 16)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_run_range, s0, min(S, s0 + chunk)) for s0 in range(0, S, chunk)]
            for fut in futs:
                fut.result()
    else:
        _run_range(0, S)
    return out.unsqueeze(0).to(torch.bfloat16)


def select_candidate_blocks_cpu(logits, compress_lens, topk_blocks, block_size):
    width = logits.size(-1)
    pad = (-width) % block_size
    scores = F.pad(logits, (0, pad), value=-float("inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks) == last, float("inf"))
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -float("inf"))
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def export_engram_meta(ckpt_dir: str, out_meta_bin: str | None, max_seq_len: int = 4096):
    sys.path.insert(0, os.path.join(ckpt_dir, "inference"))
    from engram import EngramLayout, NgramHashState
    from transformers import AutoTokenizer

    with open(os.path.join(ckpt_dir, "inference", "config.json")) as f:
        icfg = json.load(f)

    class _Args:
        pass
    args = _Args()
    for k, v in icfg.items():
        setattr(args, k, v)
    args.max_batch_size = 1
    args.max_seq_len = max_seq_len

    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    layout = EngramLayout.from_args(args)
    state = NgramHashState(args, layout, tok)

    if out_meta_bin:
        token_map = state.token_map.cpu().numpy().astype(np.int32)
        primes = state.primes.cpu().numpy().astype(np.int64)           # [2, 3, 8]
        offsets = state.offsets.cpu().numpy().astype(np.int64)         # [2, 24]
        multipliers = state.multipliers.cpu().numpy().astype(np.int64) # [2, 4]
        pad_id = int(state.pad_id)

        os.makedirs(os.path.dirname(out_meta_bin), exist_ok=True)
        with open(out_meta_bin, "wb") as fp:
            fp.write(b"G2EM0001")
            fp.write(struct.pack("<6I",
                                 len(token_map),
                                 int(args.engram_compressed_vocab_size),
                                 pad_id,
                                 len(layout.layer_ids),
                                 layout.max_ngram_size,
                                 layout.n_heads))
            fp.write(struct.pack("<2I", layout.layer_ids[0], layout.layer_ids[1]))
            fp.write(struct.pack("<2Q", layout.num_embeddings[0], layout.num_embeddings[1]))
            fp.write(token_map.tobytes())
            fp.write(primes.tobytes())
            fp.write(offsets.tobytes())
            fp.write(multipliers.tobytes())
        print(f"[oracle] wrote {out_meta_bin}: vocab={len(token_map)}, compressed={args.engram_compressed_vocab_size}, pad_id={pad_id}")
    return tok, layout, state, icfg


class ShardReader:
    def __init__(self, ckpt_dir: str):
        self.ckpt_dir = ckpt_dir
        with open(os.path.join(ckpt_dir, "model.safetensors.index.json")) as f:
            self.wm = json.load(f)["weight_map"]
        self.cur_fn = None
        self.cur_fp = None

    def _open(self, fn: str):
        if self.cur_fn != fn:
            self.cur_fp = safe_open(os.path.join(self.ckpt_dir, fn), framework="pt", device="cpu")
            self.cur_fn = fn
        return self.cur_fp

    def get(self, name: str) -> torch.Tensor:
        return self._open(self.wm[name]).get_tensor(name)

    def get_u8(self, name: str) -> torch.Tensor:
        t = self.get(name)
        return t.view(torch.uint8)

    def engram_lookup_rows(self, layer_id: int, hash_ids: np.ndarray) -> torch.Tensor:
        # Direct vectorized pread from model-00047 (L1) or model-00048 (L14) without loading 100GB tensor!
        fn = self.wm[f"layers.{layer_id}.engram.embed.weight"]
        path = os.path.join(self.ckpt_dir, fn)
        with open(path, "rb") as fp:
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hdr_len))
            base = 8 + hdr_len
            w_off = base + hdr[f"layers.{layer_id}.engram.embed.weight"]["data_offsets"][0]
            s_off = base + hdr[f"layers.{layer_id}.engram.embed.scale"]["data_offsets"][0]
            flat_ids = hash_ids.reshape(-1)
            n_rows = len(flat_ids)
            w_buf = bytearray(n_rows * 256)
            s_buf = bytearray(n_rows * 8)
            w_mv = memoryview(w_buf)
            s_mv = memoryview(s_buf)
            for i, rid in enumerate(flat_ids):
                r = int(rid)
                fp.seek(w_off + r * 256)
                fp.readinto(w_mv[i * 256 : (i + 1) * 256])
                fp.seek(s_off + r * 8)
                fp.readinto(s_mv[i * 8 : (i + 1) * 8])
            wb = torch.frombuffer(w_buf, dtype=torch.uint8).view(n_rows, 8, 32)
            sb = torch.frombuffer(s_buf, dtype=torch.uint8).view(n_rows, 8, 1)
            wf = e4m3fn_to_f32(wb)
            sf = e8m0_to_f32(sb)
            out = (wf * sf).reshape(n_rows, 256).to(torch.bfloat16)
        return out.reshape(*hash_ids.shape, 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/mnt/dsv41/DeepSeek-V4.1-Flash")
    ap.add_argument("--out-dir", default="/dev/shm/g2m")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--decode-steps", type=int, default=4)
    ap.add_argument("--engram-meta-only", action="store_true")
    ap.add_argument("--bf16-act", action="store_true", help="Use BF16 activations (matching direct BF16xFP8/FP4 TPC kernels)")
    ap.add_argument("--raw-dir", default="", help="Optional directory to unpack .bin tensors for C++ test")
    ap.add_argument("--ppl-ids-json", default="", help="JSON file with {\"ids\": [...]} for teacher-forced PPL reference")
    ap.add_argument("--ppl-out-json", default="", help="Output JSON path for teacher-forced PPL reference")
    ap.add_argument("--skip-engram-meta", action="store_true", help="Do not write engram_meta.bin to --out-dir")
    ap.add_argument("--gemm-f64", action="store_true", help="Accumulate reference linear/GEMM ops in float64 for noise-floor calibration (Y6)")
    args = ap.parse_args()

    global _USE_BF16_ACT, _GEMM_F64
    _USE_BF16_ACT = args.bf16_act
    _GEMM_F64 = bool(args.gemm_f64)

    ppl_ids = None
    if args.ppl_ids_json:
        with open(args.ppl_ids_json) as f:
            ppl_obj = json.load(f)
        ppl_ids = [int(x) for x in ppl_obj["ids"]]
        if len(ppl_ids) < 2:
            raise ValueError("--ppl-ids-json must contain at least 2 token IDs")

    max_init_seq = max(4096, (len(ppl_ids) + 64) if ppl_ids is not None else 4096)
    write_meta = (not args.skip_engram_meta) and (not args.ppl_ids_json)
    meta_out_path = os.path.join(args.out_dir, "engram_meta.bin") if write_meta else None
    if not args.ppl_ids_json:
        os.makedirs(args.out_dir, exist_ok=True)
    tok, layout, engram_hash, cfg = export_engram_meta(args.ckpt, meta_out_path, max_seq_len=max_init_seq)
    if args.engram_meta_only:
        return

    t0 = time.time()
    reader = ShardReader(args.ckpt)
    if ppl_ids is not None:
        torch.set_num_threads(4)
        input_ids = ppl_ids
        print(f"[oracle-ppl] loaded {len(input_ids)} tokens from {args.ppl_ids_json} (bf16_act={args.bf16_act}, threads={torch.get_num_threads()})", flush=True)
    else:
        input_ids = tok.encode(args.prompt, add_special_tokens=True)
        print(f"[oracle] prompt={args.prompt!r} -> {len(input_ids)} tokens: {input_ids}")

    # Precompute RoPE tables (window theta=10000 no YaRN; compressed theta=160000 YaRN 65536->factor 16)
    max_pos = len(input_ids) + (0 if ppl_ids is not None else args.decode_steps) + 16
    freqs_win = precompute_freqs_cis(64, max_pos, 0, 10000.0, 16.0, 32.0, 1.0)
    freqs_cmp = precompute_freqs_cis(64, max_pos, 65536, 160000.0, 16.0, 32.0, 1.0)

    # Persistent KV/compressor/indexer state across prefill + decode steps
    win_kv = [torch.zeros(1, 128, 512, dtype=torch.bfloat16) for _ in range(40)]
    cmp_kv = {}
    idx_k = {}
    comp_kv_state = {}
    comp_sc_state = {}
    for l in (2, 8, 14, 20):
        r = cfg["compress_ratios"][l]
        cmp_kv[l] = torch.zeros(1, max_pos // r + 4, 512, dtype=torch.bfloat16)
        idx_k[l] = torch.zeros(1, max_pos // r + 4, 128, dtype=torch.bfloat16)
        if r > 1:
            comp_kv_state[l] = torch.zeros(1, r, 512, dtype=torch.float32)
            comp_sc_state[l] = torch.full((1, r, 512), -float("inf"), dtype=torch.float32)

    save_dict = {"prompt_ids": np.array(input_ids, dtype=np.int32)}
    generated = []

    def run_step(step_ids: list[int], start_pos: int, rec_prefix: str | None, return_all_logits: bool = False):
        ids_t = torch.tensor([step_ids], dtype=torch.long)
        S = len(step_ids)
        eh = engram_hash(ids_t, start_pos, None).cpu().numpy()  # [1, S, 2, 24]
        if rec_prefix is not None:
            save_dict[f"{rec_prefix}_engram_hashes"] = eh[0].astype(np.int64)
        emb_w = reader.get("embed.weight")
        h = F.embedding(ids_t, emb_w)  # [1, S, 5120] bf16
        del emb_w
        h = h.unsqueeze(2).repeat(1, 1, 4, 1)  # [1, S, 4, 5120]
        pre_mix = torch.zeros(1, S, 4, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0

        shared_cmp_kv = None
        shared_idx_k = None
        shared_topk = None
        shared_cand = None

        kv_src_set = set(cfg["kv_source_layers"])
        idx_src_set = set(cfg["index_source_layers"])
        save_layers = {0, 1, 2, 3, 8, 14, 20, 24, 39}

        for l in range(40):
            tl0 = time.time()
            # 1. Engram (layers 1, 14)
            if l in (1, 14):
                eidx = 0 if l == 1 else 1
                emb_rows = reader.engram_lookup_rows(l, eh[:, :, eidx, :])  # [1, S, 24, 256]
                if rec_prefix is not None and l == 1:
                    save_dict[f"{rec_prefix}_l1_engram_emb"] = emb_rows[0, -1].float().numpy()
                kv_e = fp8_linear(emb_rows.flatten(-2),
                                  reader.get_u8(f"layers.{l}.engram.wkv.weight"),
                                  reader.get_u8(f"layers.{l}.engram.wkv.scale"))
                key_e, val_e = kv_e.split([4 * 5120, 5120], dim=-1)
                key_e = key_e.float().unflatten(-1, (4, 5120))
                qw = reader.get(f"layers.{l}.engram.q_weight").float()
                kw = reader.get(f"layers.{l}.engram.k_weight").float()
                wt = qw * kw
                hf = h.float()
                rstd = torch.rsqrt(hf.square().mean(-1) + 1e-20) * torch.rsqrt(key_e.square().mean(-1) + 1e-20)
                dot = (hf * wt * key_e).sum(-1) * rstd * (5120.0 ** -0.5)
                gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
                h = (hf + gate.unsqueeze(-1) * val_e.float().unsqueeze(-2)).to(torch.bfloat16)
                if rec_prefix is not None and l in save_layers:
                    save_dict[f"{rec_prefix}_l{l}_after_engram"] = h[0, -1].float().numpy()

            # 2. HC Attn pre/mixes
            residual = h
            x_flat = h.flatten(2).float()
            rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + 1e-20)
            mixes = F.linear(x_flat, reader.get(f"layers.{l}.hc_attn_fn").float()) * rsqrt
            attn_pre, attn_post, attn_comb = hc_split_sinkhorn_cpu(
                mixes, reader.get(f"layers.{l}.hc_attn_scale").float(), reader.get(f"layers.{l}.hc_attn_base").float()
            )
            x = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
            x = rmsnorm(x, reader.get(f"layers.{l}.attn_norm.weight"), 1e-20)
            if rec_prefix is not None and l in (0, 1, 2, 20):
                save_dict[f"{rec_prefix}_l{l}_h_in"] = residual[0, -1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_pre_in"] = pre_mix[0, -1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_attn_x"] = x[0, -1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_attn_pre"] = attn_pre[0, -1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_attn_post"] = attn_post[0, -1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_attn_comb"] = attn_comb[0, -1].float().numpy()

            # 3. Attention
            ratio = cfg["compress_ratios"][l]
            fc_table = freqs_cmp if ratio > 0 else freqs_win
            fc = fc_table[start_pos : start_pos + S]
            qr = rmsnorm(fp8_linear(x, reader.get_u8(f"layers.{l}.attn.wq_a.weight"),
                                    reader.get_u8(f"layers.{l}.attn.wq_a.scale")),
                         reader.get(f"layers.{l}.attn.q_norm.weight"), 1e-20)
            q = fp8_linear(qr, reader.get_u8(f"layers.{l}.attn.wq_b.weight"),
                           reader.get_u8(f"layers.{l}.attn.wq_b.scale")).unflatten(-1, (64, 512))
            q[..., -64:] = apply_rope(q[..., -64:], fc)

            kv = rmsnorm(fp8_linear(x, reader.get_u8(f"layers.{l}.attn.wkv.weight"),
                                    reader.get_u8(f"layers.{l}.attn.wkv.scale")),
                         reader.get(f"layers.{l}.attn.kv_norm.weight"), 1e-20)
            kv[..., -64:] = apply_rope(kv[..., -64:], fc)
            kv = act_quant_fp8_block32_sim(kv)
            win = 128
            if start_pos == 0:
                if S <= win:
                    win_kv[l][:, :S] = kv
                else:
                    cut = S % win
                    win_kv[l][:, cut:win] = kv[:, -win : -cut if cut else None]
                    if cut:
                        win_kv[l][:, :cut] = kv[:, -cut:]
                wkv_use = kv
                end = torch.arange(S).unsqueeze(1)
                w_idxs = (end - win + 1).clamp(0) + torch.arange(min(S, win))
                w_idxs = torch.where(w_idxs > end, -1, w_idxs).int().unsqueeze(0)
            else:
                win_kv[l][:, start_pos % win] = kv.squeeze(1)
                wkv_use = win_kv[l]
                oldest = start_pos % win + 1
                w_idxs = torch.cat([torch.arange(oldest, win), torch.arange(oldest)])
                w_idxs = torch.where(w_idxs > start_pos, -1, w_idxs).int().view(1, 1, -1)

            if ratio > 0:
                end_pos = start_pos + S
                cmp_len = end_pos // ratio
                latent = None
                if l in kv_src_set:
                    if ratio == 1:
                        latent = rmsnorm(F.linear(x, reader.get(f"layers.{l}.attn.compressor.wkv.weight")),
                                         reader.get(f"layers.{l}.attn.compressor.norm.weight"), 1e-20)
                    else:
                        xf = x.float()
                        ckv = F.linear(xf, reader.get(f"layers.{l}.attn.compressor.wkv.weight").float())
                        csc = F.linear(xf, reader.get(f"layers.{l}.attn.compressor.wgate.weight").float())
                        if start_pos == 0:
                            rem = S % ratio
                            cut = S - rem
                            if rem:
                                ckv, comp_kv_state[l][:, :rem] = ckv.split([cut, rem], dim=1)
                                csc, comp_sc_state[l][:, :rem] = csc.split([cut, rem], dim=1)
                            if S >= ratio:
                                ckv = ckv.unflatten(1, (-1, ratio))
                                csc = csc.unflatten(1, (-1, ratio))
                                pooled = (ckv * csc.softmax(dim=2)).sum(dim=2)
                                latent = rmsnorm(pooled.to(torch.bfloat16),
                                                 reader.get(f"layers.{l}.attn.compressor.norm.weight"), 1e-20)
                        else:
                            slot = start_pos % ratio
                            comp_kv_state[l][:, slot] = ckv.squeeze(1)
                            comp_sc_state[l][:, slot] = csc.squeeze(1)
                            if (start_pos + 1) % ratio == 0:
                                pooled = (comp_kv_state[l] * comp_sc_state[l].softmax(dim=1)).sum(dim=1, keepdim=True)
                                latent = rmsnorm(pooled.to(torch.bfloat16),
                                                 reader.get(f"layers.{l}.attn.compressor.norm.weight"), 1e-20)
                    shared_cmp_kv = cmp_kv[l]
                if l in idx_src_set:
                    if cmp_len == 0:
                        c_idxs = torch.empty(1, S, 0, dtype=torch.int32)
                    else:
                        if l in kv_src_set:
                            shared_idx_k = idx_k[l]
                        if l in kv_src_set and latent is not None:
                            lfc = fc_table[: S - S % ratio : ratio] if start_pos == 0 else fc_table[start_pos + 1 - ratio].unsqueeze(0)
                            ik = rmsnorm(F.linear(latent, reader.get(f"layers.{l}.attn.indexer.wk.weight")),
                                         reader.get(f"layers.{l}.attn.indexer.k_norm.weight"), 1e-20)
                            ik[..., -64:] = apply_rope(ik[..., -64:], lfc)
                            ik = act_quant_fp4_sim(ik, 32, False)
                            idx_k[l][:, start_pos // ratio : start_pos // ratio + ik.size(1)] = ik
                        iq = fp8_linear(qr, reader.get_u8(f"layers.{l}.attn.indexer.wq_b.weight"),
                                        reader.get_u8(f"layers.{l}.attn.indexer.wq_b.scale")).unflatten(-1, (32, 128))
                        iq[..., -64:] = apply_rope(iq[..., -64:], fc)
                        iq = act_quant_fp4_sim(iq, 32, False)
                        ik_use = shared_idx_k[:, :cmp_len].float()
                        iw = F.linear(x, reader.get(f"layers.{l}.attn.indexer.weights_proj.weight")).float() * ((128.0 ** -0.5) * (32.0 ** -0.5))
                        iscore = torch.einsum("bshd,btd->bsht", iq.float(), ik_use).relu_()
                        iscore = (iscore * iw.unsqueeze(-1)).sum(dim=2)
                        if start_pos == 0:
                            clens = (torch.arange(1, S + 1) // ratio).unsqueeze(-1)
                            iscore.masked_fill_(torch.arange(cmp_len) >= clens, -float("inf"))
                        else:
                            clens = cmp_len
                        if l == 20:
                            shared_cand = select_candidate_blocks_cpu(iscore, clens, 2048, 8)
                        elif l > 20:
                            iscore = iscore.masked_fill(~shared_cand, -float("inf"))
                        tk = min(512, cmp_len)
                        c_idxs = iscore.topk(tk, dim=-1, sorted=False).indices.sort(dim=-1).values
                        c_idxs = torch.where(c_idxs < clens, c_idxs + wkv_use.size(1), -1).int()
                    shared_topk = c_idxs
                else:
                    c_idxs = shared_topk

                if l in kv_src_set and latent is not None:
                    lfc = fc_table[: S - S % ratio : ratio] if start_pos == 0 else fc_table[start_pos + 1 - ratio].unsqueeze(0)
                    latent_r = latent.clone()
                    latent_r[..., -64:] = apply_rope(latent_r[..., -64:], lfc)
                    latent_r = act_quant_fp4_sim(latent_r, 16, True)
                    cmp_kv[l][:, start_pos // ratio : start_pos // ratio + latent_r.size(1)] = latent_r

                kv_all = torch.cat([wkv_use, shared_cmp_kv[:, :cmp_len]], dim=1)
                idxs_all = torch.cat([w_idxs, c_idxs], dim=-1)
            else:
                kv_all = wkv_use
                idxs_all = w_idxs

            o = sparse_attn_cpu(q, kv_all, reader.get(f"layers.{l}.attn.attn_sink"), idxs_all, 512.0 ** -0.5)
            o[..., -64:] = apply_rope(o[..., -64:], fc, inverse=True)
            # wo_a: block-diagonal 8 groups [8, 1024, 4096], dequantized to bf16 as in convert.py
            wo_a = dequant_fp8_block32(reader.get_u8(f"layers.{l}.attn.wo_a.weight"),
                                       reader.get_u8(f"layers.{l}.attn.wo_a.scale")).to(torch.bfloat16).view(8, 1024, 4096)
            o_g = o.view(1, S, 8, 4096).float()
            o_proj = torch.einsum("bsgd,grd->bsgr", o_g, wo_a.float()).to(torch.bfloat16).flatten(2)
            attn_out = fp8_linear(o_proj, reader.get_u8(f"layers.{l}.attn.wo_b.weight"),
                                  reader.get_u8(f"layers.{l}.attn.wo_b.scale"))
            # HC post (comb^T @ residual + post * attn_out)
            h = (attn_post.unsqueeze(-1) * attn_out.float().unsqueeze(-2) +
                 torch.sum(attn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)).to(torch.bfloat16)

            if rec_prefix is not None and l in save_layers:
                save_dict[f"{rec_prefix}_l{l}_attn_out"] = attn_out[0, -1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_after_attn"] = h[0, -1].float().numpy()

            # 4. HC FFN pre/mixes
            residual = h
            x_flat = h.flatten(2).float()
            rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + 1e-20)
            mixes = F.linear(x_flat, reader.get(f"layers.{l}.hc_ffn_fn").float()) * rsqrt
            ffn_pre, ffn_post, ffn_comb = hc_split_sinkhorn_cpu(
                mixes, reader.get(f"layers.{l}.hc_ffn_scale").float(), reader.get(f"layers.{l}.hc_ffn_base").float()
            )
            x = (attn_pre.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
            x = rmsnorm(x, reader.get(f"layers.{l}.ffn_norm.weight"), 1e-20)
            if rec_prefix is not None and l in (0, 2, 20):
                save_dict[f"{rec_prefix}_l{l}_ffn_x"] = x[0, -1].float().numpy()

            # 5. MoE Gate + Top-6 Routed FP4 Experts + Shared FP8 Expert
            x2d = x.view(-1, 5120)
            scores = F.linear(x2d.float(), reader.get(f"layers.{l}.ffn.gate.weight").float())
            scores = F.softplus(scores).sqrt()
            gbias = reader.get(f"layers.{l}.ffn.gate.bias").float()
            top_idx = (scores + gbias).topk(6, dim=-1).indices  # [S, 6]
            top_w = scores.gather(1, top_idx)
            top_w = (top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)) * 1.5

            # Only dequantize the unique active experts!
            xq_moe = x2d.float() if _USE_BF16_ACT else act_quant_fp8_block32_sim(x2d).float()
            y_moe = torch.zeros_like(x2d, dtype=torch.float32)
            uniq_e = torch.unique(top_idx).tolist()

            def _eval_expert(tok_i, k_i, w1_w, w1_s, w3_w, w3_s, w2_w, w2_s):
                xe = xq_moe[tok_i]
                w1 = dequant_fp4_block32(w1_w, w1_s)
                w3 = dequant_fp4_block32(w3_w, w3_s)
                g_e = F.linear(xe, w1).clamp(max=10.0)
                u_e = F.linear(xe, w3).clamp(min=-10.0, max=10.0)
                act_e = (F.silu(g_e) * u_e) * top_w[tok_i, k_i].unsqueeze(-1)
                act_b = act_e.to(torch.bfloat16)
                act_q = act_b.float() if _USE_BF16_ACT else act_quant_fp8_block32_sim(act_b).float()
                w2 = dequant_fp4_block32(w2_w, w2_s)
                return tok_i, F.linear(act_q, w2)

            if S > 32 and len(uniq_e) > 16:
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                    for b0 in range(0, len(uniq_e), 16):
                        futs = []
                        for e in uniq_e[b0 : b0 + 16]:
                            tok_i, k_i = torch.where(top_idx == e)
                            futs.append(ex.submit(
                                _eval_expert, tok_i, k_i,
                                reader.get(f"layers.{l}.ffn.experts.{e}.w1.weight"),
                                reader.get_u8(f"layers.{l}.ffn.experts.{e}.w1.scale"),
                                reader.get(f"layers.{l}.ffn.experts.{e}.w3.weight"),
                                reader.get_u8(f"layers.{l}.ffn.experts.{e}.w3.scale"),
                                reader.get(f"layers.{l}.ffn.experts.{e}.w2.weight"),
                                reader.get_u8(f"layers.{l}.ffn.experts.{e}.w2.scale"),
                            ))
                        for fut in futs:
                            tok_i, out_e = fut.result()
                            y_moe[tok_i] += out_e
            else:
                for e in uniq_e:
                    tok_i, k_i = torch.where(top_idx == e)
                    _, out_e = _eval_expert(
                        tok_i, k_i,
                        reader.get(f"layers.{l}.ffn.experts.{e}.w1.weight"),
                        reader.get_u8(f"layers.{l}.ffn.experts.{e}.w1.scale"),
                        reader.get(f"layers.{l}.ffn.experts.{e}.w3.weight"),
                        reader.get_u8(f"layers.{l}.ffn.experts.{e}.w3.scale"),
                        reader.get(f"layers.{l}.ffn.experts.{e}.w2.weight"),
                        reader.get_u8(f"layers.{l}.ffn.experts.{e}.w2.scale"),
                    )
                    y_moe[tok_i] += out_e

            # Shared expert (FP8 block-32)
            sg = fp8_linear(x2d, reader.get_u8(f"layers.{l}.ffn.shared_experts.w1.weight"),
                            reader.get_u8(f"layers.{l}.ffn.shared_experts.w1.scale")).float().clamp(max=10.0)
            su = fp8_linear(x2d, reader.get_u8(f"layers.{l}.ffn.shared_experts.w3.weight"),
                            reader.get_u8(f"layers.{l}.ffn.shared_experts.w3.scale")).float().clamp(min=-10.0, max=10.0)
            s_out = fp8_linear((F.silu(sg) * su).to(torch.bfloat16),
                               reader.get_u8(f"layers.{l}.ffn.shared_experts.w2.weight"),
                               reader.get_u8(f"layers.{l}.ffn.shared_experts.w2.scale")).float()
            ffn_out = (y_moe + s_out).to(torch.bfloat16).view(1, S, 5120)

            h = (ffn_post.unsqueeze(-1) * ffn_out.float().unsqueeze(-2) +
                 torch.sum(ffn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)).to(torch.bfloat16)
            pre_mix = ffn_pre

            if rec_prefix is not None and l in save_layers:
                save_dict[f"{rec_prefix}_l{l}_top_idx"] = top_idx[-1].int().numpy()
                save_dict[f"{rec_prefix}_l{l}_top_w"] = top_w[-1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_y_moe"] = y_moe[-1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_s_out"] = s_out[-1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_after_ffn"] = h[0, -1].float().numpy()
                save_dict[f"{rec_prefix}_l{l}_pre_mix"] = pre_mix[0, -1].float().numpy()
            if l % 5 == 0 or l == 39:
                print(f"  [step start={start_pos} S={S}] layer {l:2d}/39 ({time.time()-tl0:.2f}s, {len(uniq_e)} uniq experts)", flush=True)

        h_final = (pre_mix.unsqueeze(-1) * h.float()).sum(dim=2).to(torch.bfloat16)
        if return_all_logits:
            h_norm_all = rmsnorm(h_final[0], reader.get("norm.weight"), 1e-20).float()  # [S, 5120]
            head_w = reader.get("head.weight").float()
            n_pred = S - 1
            nll_list = []
            argmax_ids = []
            top1_lps = []
            for i0 in range(0, n_pred, 128):
                i1 = min(n_pred, i0 + 128)
                lg = _linear_ref(h_norm_all[i0:i1], head_w).double()  # [B, 129280]
                lse = torch.logsumexp(lg, dim=-1)
                tgts = torch.tensor(step_ids[i0 + 1 : i1 + 1], dtype=torch.long)
                tgt_lg = lg.gather(1, tgts.unsqueeze(1)).squeeze(1)
                top_v, top_i = lg.max(dim=-1)
                nll_list.extend((lse - tgt_lg).tolist())
                argmax_ids.extend(top_i.tolist())
                top1_lps.extend((top_v - lse).tolist())
            del head_w
            return nll_list, argmax_ids, top1_lps
        h_norm = rmsnorm(h_final[:, -1], reader.get("norm.weight"), 1e-20)
        head_w = reader.get("head.weight").float()
        logits = _linear_ref(h_norm.float(), head_w)[0]  # [129280]
        del head_w
        return logits, h_norm[0].float().numpy()

    if ppl_ids is not None:
        nll_list, argmax_ids, top1_lps = run_step(input_ids, 0, rec_prefix=None, return_all_logits=True)
        ppl = math.exp(sum(nll_list) / len(nll_list))
        out_path = args.ppl_out_json or os.path.join(
            args.out_dir, "oracle_ppl_bf16_v41.json" if args.bf16_act else "oracle_ppl_mxfp8_v41.json"
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        payload = {
            "about": f"CPU teacher-forced PPL reference from dsv41_golden_oracle.py (bf16_act={args.bf16_act})",
            "ckpt": args.ckpt,
            "bf16_act": bool(args.bf16_act),
            "tokens": len(nll_list),
            "ppl": round(ppl, 6),
            "ids": input_ids,
            "nll": [round(float(x), 6) for x in nll_list],
            "argmax_ids": [int(x) for x in argmax_ids],
            "top1_logprobs": [round(float(x), 6) for x in top1_lps],
        }
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp)
        print(f"[oracle-ppl] DONE in {time.time()-t0:.1f}s -> {out_path} | tokens={len(nll_list)} | ppl={ppl:.6f}", flush=True)
        return

    logits0, hnorm0 = run_step(input_ids, 0, rec_prefix="s0")
    top10_v, top10_i = logits0.topk(10)
    next_id = int(top10_i[0])
    generated.append(next_id)
    save_dict["step0_hnorm"] = hnorm0
    save_dict["step0_logits"] = logits0.numpy()
    save_dict["step0_top10_ids"] = top10_i.int().numpy()
    save_dict["step0_top10_vals"] = top10_v.float().numpy()
    print(f"[oracle] prefill next token: id={next_id} ({tok.decode([next_id])!r}) top5={[(int(i), round(float(v), 3)) for i, v in zip(top10_i[:5], top10_v[:5])]}", flush=True)

    pos = len(input_ids)
    cur_id = next_id
    for ds in range(1, args.decode_steps):
        logits, _ = run_step([cur_id], pos, rec_prefix=("s1" if ds == 1 else None))
        t5v, t5i = logits.topk(5)
        cur_id = int(t5i[0])
        generated.append(cur_id)
        save_dict[f"step{ds}_logits"] = logits.numpy()
        save_dict[f"step{ds}_top5_ids"] = t5i.int().numpy()
        print(f"[oracle] decode step {ds} (pos={pos}): id={cur_id} ({tok.decode([cur_id])!r}) top5={[(int(i), round(float(v), 3)) for i, v in zip(t5i, t5v)]}")
        pos += 1

    save_dict["generated_ids"] = np.array(generated, dtype=np.int32)
    out_npz = os.path.join(args.out_dir, "golden_oracle_bf16.npz" if args.bf16_act else "golden_oracle.npz")
    np.savez(out_npz, **save_dict)
    if args.raw_dir:
        os.makedirs(args.raw_dir, exist_ok=True)
        for k, v in save_dict.items():
            np.ascontiguousarray(v).tofile(os.path.join(args.raw_dir, f"{k}.bin"))
    print(f"[oracle] DONE in {time.time()-t0:.1f}s -> {out_npz} | full text: {tok.decode(input_ids + generated)!r}")


if __name__ == "__main__":
    main()
