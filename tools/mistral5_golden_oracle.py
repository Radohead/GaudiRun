#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU streaming Golden Oracle for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).

Reads directly from the packed G2EW0001 .g2w file layer-by-layer (low RAM footprint),
verifies exact end-to-end packing + math (3-stream WideRes, 32L GDP Householder-3,
8L NoPE SparseMQA + DSA indexer, 4 Dense + 28 Shortcut MXFP4 MoE, clamped squared-ReLU,
1L MTP-3 step-1 logits), and saves golden_oracle_m5.npz.

Usage:
    python3 tools/mistral5_golden_oracle.py --g2w <PATH.g2w> --tekken <tekken.json> --out <OUT.npz>
    python3 tools/mistral5_golden_oracle.py --g2w <PATH.g2w> --ppl-ids-json <IDS.json> --out-ppl-json <PPL.json> [--max-tokens N]
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import pathlib
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

try:
    import regex as re_mod
except ImportError:
    re_mod = None

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def encode_tekken_py(tekken_path: str, text: str, add_bos: bool = True) -> list[int]:
    """Minimal exact Tekken v15 encoder for golden-oracle prompt & parity testing."""
    with open(tekken_path, encoding="utf-8") as fh:
        d = json.load(fh)
    cfg = d["config"]
    offset = int(cfg.get("default_num_special_tokens", 1000))
    pat = cfg["pattern"]
    raw_to_rank: dict[bytes, int] = {}
    for entry in d["vocab"]:
        b = base64.b64decode(entry["token_bytes"])
        if b not in raw_to_rank:
            raw_to_rank[b] = int(entry["rank"])
    specials = [
        (s["token_str"], int(s["rank"]))
        for s in d.get("special_tokens", [])
        if s.get("token_str")
    ]
    specials.sort(key=lambda x: len(x[0]), reverse=True)
    rx = re_mod.compile(pat) if re_mod is not None else None

    def bpe_bytes(raw: bytes) -> list[int]:
        if len(raw) == 1:
            return [offset + raw_to_rank[raw]]
        parts = [raw[i : i + 1] for i in range(len(raw))]
        while len(parts) > 1:
            best_r = 1 << 30
            best_i = -1
            for i in range(len(parts) - 1):
                r = raw_to_rank.get(parts[i] + parts[i + 1])
                if r is not None and r < best_r:
                    best_r = r
                    best_i = i
            if best_i < 0:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        return [offset + raw_to_rank[p] for p in parts]

    def enc_plain(piece: str) -> list[int]:
        if not piece:
            return []
        if rx is None:
            raise RuntimeError("Python 'regex' package is required for Tekken v15 encoding")
        out: list[int] = []
        for w in rx.findall(piece):
            out.extend(bpe_bytes(w.encode("utf-8")))
        return out

    ids: list[int] = []
    if add_bos:
        ids.append(1)
    i = 0
    start = 0
    n = len(text)
    while i < n:
        matched = False
        for s_str, s_id in specials:
            if text.startswith(s_str, i):
                ids.extend(enc_plain(text[start:i]))
                ids.append(s_id)
                i += len(s_str)
                start = i
                matched = True
                break
        if not matched:
            i += 1
    ids.extend(enc_plain(text[start:]))
    return ids


def decode_tekken_py(tekken_path: str, ids: list[int]) -> str:
    with open(tekken_path, encoding="utf-8") as fh:
        d = json.load(fh)
    offset = int(d["config"].get("default_num_special_tokens", 1000))
    id_to_bytes: dict[int, bytes] = {}
    for entry in d["vocab"]:
        id_to_bytes[offset + int(entry["rank"])] = base64.b64decode(entry["token_bytes"])
    for s in d.get("special_tokens", []):
        id_to_bytes[int(s["rank"])] = s.get("token_str", "").encode("utf-8")
    raw = b"".join(id_to_bytes.get(int(i), b"") for i in ids)
    return raw.decode("utf-8", errors="replace")


class G2wReader:
    def __init__(self, path: str) -> None:
        self.fh = open(path, "rb")
        magic = self.fh.read(8)
        assert magic == b"G2EW0001", f"unexpected magic {magic!r}"
        hlen = struct.unpack("<Q", self.fh.read(8))[0]
        hdr = json.loads(self.fh.read(hlen))
        self.cfg = hdr["config"]
        self.data_start = int(hdr["data_start"])
        self.tensors = hdr["tensors"]

    def close(self) -> None:
        self.fh.close()

    def get_f32(self, name: str) -> torch.Tensor:
        info = self.tensors[name]
        self.fh.seek(self.data_start + int(info["offset"]))
        buf = self.fh.read(int(info["bytes"]))
        dt = info["dtype"]
        shape = tuple(info["shape"])
        if dt == "f32":
            arr = np.frombuffer(buf, dtype=np.float32).copy().reshape(shape)
            return torch.from_numpy(arr)
        if dt == "bf16":
            u16 = np.frombuffer(buf, dtype=np.uint16).copy().reshape(shape)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return torch.from_numpy(f32)
        raise ValueError(f"{name}: unexpected dtype {dt}")

    def get_expert_mxfp4_f32(self, prefix: str, which: str, e: int) -> torch.Tensor:
        """Return dequantized dense matrix W [N, K] FP32 for single expert `e`."""
        iw = self.tensors[f"{prefix}.{which}.wq"]
        is_ = self.tensors[f"{prefix}.{which}.bs"]
        _, kh, n_dim = iw["shape"]
        _, k32, _ = is_["shape"]
        w_eb = kh * n_dim
        s_eb = k32 * n_dim
        self.fh.seek(self.data_start + int(iw["offset"]) + e * w_eb)
        wq = np.frombuffer(self.fh.read(w_eb), dtype=np.uint8).copy().reshape(kh, n_dim)
        self.fh.seek(self.data_start + int(is_["offset"]) + e * s_eb)
        bs = np.frombuffer(self.fh.read(s_eb), dtype=np.uint8).copy().reshape(k32, n_dim)

        # Undo 256-col interleave along N: [K, N/256, 128, 2] -> [K, N/256, 2, 128] -> [K, N]
        def un_il(a: np.ndarray) -> np.ndarray:
            kd, nd = a.shape
            return np.ascontiguousarray(a.reshape(kd, nd // 256, 128, 2).transpose(0, 1, 3, 2).reshape(kd, nd))

        wq_lin = un_il(wq)
        bs_lin = un_il(bs)
        lo = E2M1_LUT[torch.from_numpy((wq_lin & 0x0F).astype(np.int64))]
        hi = E2M1_LUT[torch.from_numpy((wq_lin >> 4).astype(np.int64))]
        w_full = torch.empty((kh * 2, n_dim), dtype=torch.float32)
        w_full[0::2, :] = lo
        w_full[1::2, :] = hi

        s_t = torch.from_numpy(bs_lin.astype(np.int32))
        s_pow = torch.where(s_t == 0, torch.zeros_like(s_t, dtype=torch.float32), torch.ldexp(torch.ones_like(s_t, dtype=torch.float32), s_t - 6 - 127))
        s_exp = s_pow.repeat_interleave(32, dim=0)
        return (w_full * s_exp).t().contiguous()  # [N, K]


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return bf16_round(x * torch.rsqrt(var + eps) * w)


def wide_read_norm(streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
    # streams: [T, 3, H]
    f = bf16_round(torch.sigmoid(read_logit)).view(1, 3, 1)
    mix = bf16_round((streams * f).sum(dim=1))
    return rms_norm(mix, norm_w, eps)


def wide_write(streams: torch.Tensor, upd: torch.Tensor, write_logit: torch.Tensor, ret_logit: torch.Tensor, max_forget: float) -> torch.Tensor:
    w = (2.0 * torch.sigmoid(write_logit)).view(1, 3, 1)
    ret = (1.0 - max_forget * torch.sigmoid(-ret_logit)).view(1, 3, 1)
    return bf16_round(streams * ret + upd.unsqueeze(1) * w)


def clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    c = bf16_round(scale * torch.tanh(x / scale))
    r = F.relu(c)
    return bf16_round(r * r)


_GEMM_F64 = False


def _gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference matmul honoring --gemm-f64 for rounding noise-floor calibration (Y6)."""
    if _GEMM_F64:
        return (a.to(torch.float64) @ b.to(torch.float64)).to(torch.float32)
    return a @ b


def run_mqa_dsa(x_attn: torch.Tensor, g2w: G2wReader, p: str, cfg: dict) -> tuple[torch.Tensor, torch.Tensor]:
    t_len = x_attn.shape[0]
    nh = int(cfg["num_attention_heads"])
    d = int(cfg["head_dim"])
    ind_h = int(cfg["index_n_heads"])
    ind_d = int(cfg["index_head_dim"])
    idx_eps = float(cfg["indexer_norm_eps"])

    wqkv = g2w.get_f32(f"{p}.mqa.wqkv")
    qkv = _gemm(x_attn, wqkv.t())
    q = qkv[:, : nh * d].view(t_len, nh, d)
    k = qkv[:, nh * d : nh * d + d]
    v = qkv[:, nh * d + d :]

    # Compute DSA Lightning Indexer scores (sanity/telemetry for T<=2048)
    iwkw = g2w.get_f32(f"{p}.idx.wkw")
    ikw = _gemm(x_attn, iwkw.t())
    ik = F.layer_norm(ikw[:, :ind_d], (ind_d,), g2w.get_f32(f"{p}.idx.k_norm_w"), g2w.get_f32(f"{p}.idx.k_norm_b"), idx_eps)
    iw = ikw[:, ind_d:]
    q_in = F.layer_norm(x_attn, (x_attn.shape[-1],), g2w.get_f32(f"{p}.idx.q_norm_w"), g2w.get_f32(f"{p}.idx.q_norm_b"), idx_eps)
    iq = _gemm(q_in, g2w.get_f32(f"{p}.idx.wq").t()).view(t_len, ind_h, ind_d)
    w_scale = 1.0 / (math.sqrt(ind_d) * math.sqrt(ind_h))
    dots = torch.einsum("thd,jd->thj", iq, ik)
    isc = torch.einsum("thj,th->tj", F.relu(dots), iw * w_scale)

    # Causal NoPE MQA SDPA (for T <= topk=2048, exact causal == top-2048)
    scores = torch.einsum("thd,jd->htj", q, k) * (1.0 / math.sqrt(d))
    causal = torch.triu(torch.full((t_len, t_len), -1e30, dtype=torch.float32), diagonal=1)
    probs = F.softmax(scores + causal.unsqueeze(0), dim=-1)
    att = torch.einsum("htj,jd->thd", probs, v).reshape(t_len, nh * d)
    out = bf16_round(_gemm(att, g2w.get_f32(f"{p}.mqa.wo").t()))
    return out, isc


def run_shortcut_moe(x_sc: torch.Tensor, x_ffn: torch.Tensor, g2w: G2wReader, p: str, cfg: dict) -> torch.Tensor:
    t_len = x_sc.shape[0]
    routed_scale = float(cfg["routed_scale"])
    clamp_scale = float(cfg["clamped_relu2_scale"])
    eps = float(cfg["rms_norm_eps"])
    topk = int(cfg["num_experts_per_tok"])

    gate_w = g2w.get_f32(f"{p}.moe.gate")
    bias = g2w.get_f32(f"{p}.moe.bias")
    logits = _gemm(x_sc, gate_w.t())
    s = torch.sigmoid(logits)
    pick_score = s + bias.unsqueeze(0)
    # Match lower-index tie-break explicitly
    top_idx = torch.zeros((t_len, topk), dtype=torch.int64)
    top_rw = torch.zeros((t_len, topk), dtype=torch.float32)
    for t in range(t_len):
        ps = pick_score[t].clone()
        chosen = []
        for _ in range(topk):
            mx = ps.max()
            ei = int((ps == mx).nonzero(as_tuple=False)[0].item())
            chosen.append(ei)
            ps[ei] = -1e30
        ct = torch.tensor(chosen, dtype=torch.int64)
        sw = s[t, ct]
        top_idx[t] = ct
        top_rw[t] = (sw / sw.sum()) * routed_scale

    lat = bf16_round(_gemm(x_sc, g2w.get_f32(f"{p}.moe.down").t()))
    comb = torch.zeros_like(lat)
    cache_w1: dict[int, torch.Tensor] = {}
    cache_w2: dict[int, torch.Tensor] = {}
    for t in range(t_len):
        acc = torch.zeros(lat.shape[-1], dtype=torch.float32)
        for j in range(topk):
            e = int(top_idx[t, j].item())
            if e not in cache_w1:
                cache_w1[e] = g2w.get_expert_mxfp4_f32(f"{p}.moe", "w1", e)
                cache_w2[e] = g2w.get_expert_mxfp4_f32(f"{p}.moe", "w2", e)
            h1 = _gemm(lat[t], cache_w1[e].t())
            act = clamped_relu2(h1, clamp_scale)
            ye = bf16_round(_gemm(act, cache_w2[e].t()))
            acc = acc + top_rw[t, j] * ye
        comb[t] = bf16_round(acc)
    comb = rms_norm(comb, g2w.get_f32(f"{p}.moe.norm"), eps)
    routed_out = bf16_round(_gemm(comb, g2w.get_f32(f"{p}.moe.up").t()))

    sh_h1 = _gemm(x_ffn, g2w.get_f32(f"{p}.sh.w1").t())
    sh_act = clamped_relu2(sh_h1, clamp_scale)
    shared_out = bf16_round(_gemm(sh_act, g2w.get_f32(f"{p}.sh.w2").t()))
    return bf16_round(routed_out + shared_out)


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU streaming Golden Oracle for Mistral 5 Nano")
    ap.add_argument("--g2w", required=True)
    ap.add_argument("--tekken", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--ppl-ids-json", default="", help="PPL JSON mode: token-id JSON with 'ids' (skips .npz mode)")
    ap.add_argument("--out-ppl-json", default="", help="PPL JSON mode: output path for canonical PPL JSON")
    ap.add_argument("--max-tokens", type=int, default=0, help="PPL JSON mode: cap token count (0 = all)")
    ap.add_argument("--gemm-f64", action="store_true", help="Accumulate reference GEMMs in float64 to measure FP32 rounding noise floor (Y6)")
    args = ap.parse_args()

    global _GEMM_F64
    _GEMM_F64 = bool(args.gemm_f64)

    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    ppl_mode = bool(args.ppl_ids_json)
    if ppl_mode:
        if not pathlib.Path(args.ppl_ids_json).is_file():
            print(f"[oracle] ERROR: ids file not found: {args.ppl_ids_json}", file=sys.stderr)
            return 2
        with open(args.ppl_ids_json, "r", encoding="utf-8") as f:
            ppl_src = json.load(f)
        if not isinstance(ppl_src, dict) or not ppl_src.get("ids"):
            print(f"[oracle] ERROR: {args.ppl_ids_json} has no 'ids'", file=sys.stderr)
            return 2
        ids = [int(x) for x in ppl_src["ids"]]
        if args.max_tokens > 0:
            ids = ids[: args.max_tokens]
        if len(ids) < 2:
            print(f"[oracle] ERROR: need >= 2 token ids, got {len(ids)}", file=sys.stderr)
            return 2
        if not args.out_ppl_json:
            print("[oracle] ERROR: --out-ppl-json is required with --ppl-ids-json", file=sys.stderr)
            return 2
        print(f"[oracle] PPL mode: T={len(ids)} tokens from {args.ppl_ids_json}", flush=True)
    else:
        if not args.tekken or not args.out:
            ap.error("--tekken and --out are required unless --ppl-ids-json is given")
        ids = encode_tekken_py(args.tekken, args.prompt, add_bos=True)
        print(f"[oracle] prompt={args.prompt!r} -> {len(ids)} tokens: {ids}", flush=True)

    g2w = G2wReader(args.g2w)
    cfg = g2w.cfg
    h_dim = int(cfg["hidden_size"])
    n_blocks = int(cfg["blocks"])
    eps = float(cfg["rms_norm_eps"])
    max_forget = float(cfg["wide_residual_max_forget"])
    clamp_scale = float(cfg["clamped_relu2_scale"])
    t_len = len(ids)
    if ppl_mode:
        index_topk = int(cfg.get("index_topk", 2048))
        if t_len > index_topk:
            print(
                f"[oracle] WARNING: T={t_len} > index_topk={index_topk}; "
                f"full-causal MQA is not exact DSA top-k beyond index_topk",
                flush=True,
            )

    embed_w = g2w.get_f32("embed.weight")
    tok_t = torch.tensor(ids, dtype=torch.int64)
    emb = embed_w[tok_t]  # [T, H]
    streams = emb.unsqueeze(1).repeat(1, 3, 1).contiguous()  # [T, 3, H]

    block_last_norms = []
    block_traces = []
    for b in range(n_blocks):
        p = f"B{b}"
        mk = cfg["layer_types"][b]
        fk = cfg["ffn_types"][b]
        x_attn = wide_read_norm(streams, g2w.get_f32(f"{p}.attn.read_logit"), g2w.get_f32(f"{p}.attn_norm.weight"), eps)
        x_sc = None
        if fk == "moe":
            x_sc = wide_read_norm(streams, g2w.get_f32(f"{p}.sc.read_logit"), g2w.get_f32(f"{p}.sc_norm.weight"), eps)

        if mk == "gdp":
            nh = int(cfg["gdp_heads"])
            dk = int(cfg["gdp_k_dim"])
            dv = int(cfg["gdp_v_dim"])
            hh = int(cfg["gdp_num_householder"])
            c_conv = nh * dk + nh * hh * dk + nh * hh * dv  # 16896
            qkvg = _gemm(x_attn, g2w.get_f32(f"{p}.gdp.wqkvg").t())
            qkv_raw = qkvg[:, :c_conv]
            gate = qkvg[:, c_conv:]
            db = _gemm(x_attn, g2w.get_f32(f"{p}.gdp.wdb").t())
            conv_w = g2w.get_f32(f"{p}.gdp.conv")  # [4, 16896]
            qkv_c = torch.zeros_like(qkv_raw)
            for t in range(t_len):
                acc = torch.zeros(c_conv, dtype=torch.float32)
                for j in range(4):
                    src_t = t - 3 + j
                    if src_t >= 0:
                        acc = acc + qkv_raw[src_t] * conv_w[j]
                qkv_c[t] = bf16_round(F.silu(acc))
            a_log = g2w.get_f32(f"{p}.gdp.a_log")
            dt_bias = g2w.get_f32(f"{p}.gdp.dt_bias")
            neg_a = -torch.exp(a_log)
            q_scale = 1.0 / math.sqrt(dk)

            q_all = qkv_c[:, : nh * dk].view(t_len, nh, dk)
            k_all = qkv_c[:, nh * dk : nh * dk + nh * hh * dk].view(t_len, nh, hh, dk)
            v_all = qkv_c[:, nh * dk + nh * hh * dk :].view(t_len, nh, hh, dv)
            state = torch.zeros((nh, dv, dk), dtype=torch.float32)
            y_all = torch.zeros((t_len, nh, dv), dtype=torch.float32)
            for t in range(t_len):
                dec = torch.exp(neg_a * F.softplus(db[t, :nh] + dt_bias)).view(nh, 1, 1)
                state = state * dec
                for hhi in range(hh):
                    kh = k_all[t, :, hhi, :]
                    kh = kh * torch.rsqrt(kh.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                    vh = v_all[t, :, hhi, :]
                    bh = torch.sigmoid(db[t, nh:].view(nh, hh)[:, hhi]).view(nh, 1)
                    pred = torch.einsum("hvk,hk->hv", state, kh)
                    delta = (vh - pred) * bh
                    state = state + torch.einsum("hv,hk->hvk", delta, kh)
                qt = q_all[t]
                qt = qt * torch.rsqrt(qt.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * q_scale
                y_all[t] = torch.einsum("hvk,hk->hv", state, qt)
            yg = bf16_round(y_all) * F.silu(gate.view(t_len, nh, dv))
            o_norm = g2w.get_f32(f"{p}.gdp.o_norm").view(1, nh, dv)
            og = rms_norm(yg, o_norm, eps).reshape(t_len, nh * dv)
            attn_out = bf16_round(_gemm(og, g2w.get_f32(f"{p}.gdp.wo").t()))
        else:
            attn_out, _ = run_mqa_dsa(x_attn, g2w, p, cfg)

        streams = wide_write(streams, attn_out, g2w.get_f32(f"{p}.attn.write_logit"), g2w.get_f32(f"{p}.attn.ret_logit"), max_forget)

        if fk != "none":
            x_ffn = wide_read_norm(streams, g2w.get_f32(f"{p}.ffn.read_logit"), g2w.get_f32(f"{p}.ffn_norm.weight"), eps)
            if fk == "dense":
                h1 = _gemm(x_ffn, g2w.get_f32(f"{p}.ffn.w1").t())
                a1 = clamped_relu2(h1, clamp_scale)
                ffn_upd = bf16_round(_gemm(a1, g2w.get_f32(f"{p}.ffn.w2").t()))
            else:
                assert x_sc is not None
                ffn_upd = run_shortcut_moe(x_sc, x_ffn, g2w, p, cfg)
            streams = wide_write(streams, ffn_upd, g2w.get_f32(f"{p}.ffn.write_logit"), g2w.get_f32(f"{p}.ffn.ret_logit"), max_forget)

        block_last_norms.append(float(streams[-1].float().norm().item()))
        block_traces.append(streams[-1].reshape(-1).numpy().astype(np.float32))
        if (b + 1) % 8 == 0 or b == n_blocks - 1:
            print(f"  block {b + 1:2d}/{n_blocks} ({mk}/{fk}): last_norm={block_last_norms[-1]:.3f}, {time.time() - t0:.1f}s", flush=True)

    h_final = wide_read_norm(streams, g2w.get_f32("wide_readout.read_logit"), g2w.get_f32("norm.weight"), eps)

    if ppl_mode:
        lm_head = g2w.get_f32("lm_head.weight")
        g2w.close()
        nll: list[float] = []
        argmax_ids: list[int] = []
        top1_logprobs: list[float] = []
        micro = 32
        for r0 in range(0, t_len - 1, micro):
            r1 = min(r0 + micro, t_len - 1)
            logits_mb = _gemm(h_final[r0:r1], lm_head.t()).to(torch.float64)  # [rows, V]
            log_probs = F.log_softmax(logits_mb, dim=-1)
            targets = torch.tensor(ids[r0 + 1 : r1 + 1], dtype=torch.int64)
            rows = torch.arange(r1 - r0, dtype=torch.int64)
            tgt_lp = log_probs[rows, targets]
            top_i = torch.argmax(logits_mb, dim=-1)
            top_lp = log_probs.gather(1, top_i.unsqueeze(1)).squeeze(1)
            nll.extend(float(x) for x in (-tgt_lp).tolist())
            argmax_ids.extend(int(x) for x in top_i.tolist())
            top1_logprobs.extend(float(x) for x in top_lp.tolist())
            print(f"  [ppl] rows {r0}..{r1 - 1}/{t_len - 1} ({time.time() - t0:.1f}s)", flush=True)
        ppl = math.exp(sum(nll) / max(1, len(nll)))
        out_obj = {
            "tokens": len(nll),
            "ppl": ppl,
            "ids": ids,
            "nll": nll,
            "argmax_ids": argmax_ids,
            "top1_logprobs": top1_logprobs,
        }
        out_path = pathlib.Path(args.out_ppl_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
        print(
            f"[oracle] PPL={ppl:.6f} tokens={len(nll)} -> {args.out_ppl_json} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        return 0

    lm_head = g2w.get_f32("lm_head.weight")
    logits = _gemm(h_final[-1], lm_head.t())
    probs = F.softmax(logits, dim=-1)
    topv, topi = torch.topk(logits, 16)
    top_ids = topi.tolist()
    top_vals = topv.tolist()
    top_probs = probs[topi].tolist()

    print("[oracle] Top-5 next-token predictions:", flush=True)
    for rank in range(5):
        s_tok = decode_tekken_py(args.tekken, [top_ids[rank]])
        print(f"  #{rank + 1}: id={top_ids[rank]:6d} logit={top_vals[rank]:8.4f} prob={top_probs[rank]:.4f} text={s_tok!r}", flush=True)
    pred0 = int(top_ids[0])
    pred0_text = decode_tekken_py(args.tekken, [pred0])

    # MTP-3 Step-1 logits
    mtp_top_ids = []
    mtp_logits_np = np.zeros(0, dtype=np.float32)
    if cfg.get("has_mtp") and "MTP.linear" in g2w.tensors:
        mtp_toks = torch.tensor(ids[1:] + [pred0], dtype=torch.int64)
        e_m = rms_norm(embed_w[mtp_toks], g2w.get_f32("MTP.norm_e"), eps)
        h_m = rms_norm(h_final, g2w.get_f32("MTP.norm_h"), eps)
        eh = torch.cat([e_m, h_m], dim=-1)
        x_m = bf16_round(_gemm(eh, g2w.get_f32("MTP.linear").t()))
        xa_m = rms_norm(x_m, g2w.get_f32("MTP.L0.attn_norm.weight"), eps)
        xsc_m = rms_norm(x_m, g2w.get_f32("MTP.L0.sc_norm.weight"), eps)
        ao_m, _ = run_mqa_dsa(xa_m, g2w, "MTP.L0", cfg)
        x_mid = bf16_round(x_m + ao_m)
        xf_m = rms_norm(x_mid, g2w.get_f32("MTP.L0.ffn_norm.weight"), eps)
        fo_m = run_shortcut_moe(xsc_m, xf_m, g2w, "MTP.L0", cfg)
        x_out = bf16_round(x_mid + fo_m)
        mh_final = rms_norm(x_out, g2w.get_f32("MTP.norm"), eps)
        mtp_logits = _gemm(mh_final[-1], lm_head.t())
        mtp_logits_np = mtp_logits.numpy().astype(np.float32)
        mtv, mti = torch.topk(mtp_logits, 5)
        mtp_top_ids = mti.tolist()
        print("[oracle] MTP-1 Top-3 draft predictions (after pred0):", flush=True)
        for rank in range(3):
            st = decode_tekken_py(args.tekken, [mtp_top_ids[rank]])
            print(f"  MTP#{rank + 1}: id={mtp_top_ids[rank]:6d} logit={float(mtv[rank]):8.4f} text={st!r}", flush=True)

    g2w.close()
    np.savez_compressed(
        args.out,
        prompt=np.array(args.prompt),
        prompt_ids=np.array(ids, dtype=np.int32),
        block_traces=np.stack(block_traces, axis=0),
        h_final=h_final[-1].numpy().astype(np.float32),
        last_logits=logits.numpy().astype(np.float32),
        top16_ids=np.array(top_ids, dtype=np.int32),
        top16_logits=np.array(top_vals, dtype=np.float32),
        mtp1_logits=mtp_logits_np,
    )
    print(f"[oracle] saved {args.out} in {time.time() - t0:.1f}s (pred0={pred0_text!r})", flush=True)
    if "Paris" not in pred0_text:
        print(f"[FAIL] sanity check failed: expected ' Paris' for {args.prompt!r}, got {pred0_text!r}", file=sys.stderr)
        return 1
    print("[PASS] Golden Oracle sanity check PASSED: top-1 token matches expected factual answer!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
