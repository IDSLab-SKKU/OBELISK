"""Shared helpers for the Llama-3 layer-0 reference (mirrors BERT _common.py).
All math in float64. Weights returned in [in, out] form (Y = X @ W).
Dims come from the HF config of OBELISK_LLAMA_MODEL (default = Llama-3-8B
mirror); the constants below are the fallback if the config cannot be loaded."""
import numpy as np
import torch

DT = torch.float64
DEV = "cpu"                      # layer-0 reference is small; CPU float64 is exact + simple
# The gated repo "meta-llama/Meta-Llama-3-8B" needs an HF token.
# NousResearch/Meta-Llama-3-8B is an ungated mirror of the IDENTICAL base
# weights (config byte-for-byte match: hidden 4096, heads 32, kv_heads 8,
# intermediate 14336, rms_eps 1e-5, rope_theta 5e5, vocab 128256), so the
# float64 reference fixtures are the same. Set
# OBELISK_LLAMA_MODEL to point at another copy of the same weights.
import os
MODEL = os.environ.get("OBELISK_LLAMA_MODEL", "NousResearch/Meta-Llama-3-8B")

# Fallback constants (= Llama-3-8B). _load_config_dims() overwrites them from
# the HF config of MODEL; on any load failure they stay as-is, which keeps the
# default behavior byte-compatible with the original hardcoded module.
HIDDEN = 4096
N_HEADS = 32
N_KV_HEADS = 8
HEAD_DIM = 128
INTERMEDIATE = 14336
RMS_EPS = 1e-5
ROPE_THETA = 500000.0
ROPE_SCALING = None   # llama3-type rope_scaling dict, else None

def _load_config_dims():
    """Populate module dims from the HF config of MODEL (config-only download,
    no weights). Silent fallback to the Llama-3-8B constants above on failure."""
    global HIDDEN, N_HEADS, N_KV_HEADS, HEAD_DIM, INTERMEDIATE
    global RMS_EPS, ROPE_THETA, ROPE_SCALING
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(MODEL)
    except Exception as e:                                  # offline / bad id
        import warnings
        warnings.warn(f"_llama_common: config load failed for {MODEL!r} ({e}); "
                      "falling back to Llama-3-8B constants")
        return
    HIDDEN = int(cfg.hidden_size)
    N_HEADS = int(cfg.num_attention_heads)
    N_KV_HEADS = int(getattr(cfg, "num_key_value_heads", None) or N_HEADS)
    HEAD_DIM = int(getattr(cfg, "head_dim", None)
                   or cfg.hidden_size // cfg.num_attention_heads)
    INTERMEDIATE = int(cfg.intermediate_size)
    RMS_EPS = float(cfg.rms_norm_eps)
    # transformers >=5 standardizes rope config into a rope_parameters dict
    # (rope_theta lives inside it; rope_type "default" when unscaled). Older
    # versions expose rope_theta as a plain attribute and rope_scaling as
    # None-or-dict with a "type"/"rope_type" key. Handle both layouts.
    rp = (getattr(cfg, "rope_parameters", None)
          or getattr(cfg, "rope_scaling", None) or {})
    ROPE_THETA = float(getattr(cfg, "rope_theta", None)
                       or rp.get("rope_theta") or ROPE_THETA)
    rope_type = rp.get("rope_type", rp.get("type", "default"))
    ROPE_SCALING = dict(rp) if rope_type == "llama3" else None

_load_config_dims()

def load_layer0():
    """Return (embed_tokens, layer0, tokenizer) from HF. The model stays in its
    NATIVE precision (bf16) — converting the whole 8B model to float64 would need
    ~64GB RAM. The reference math is numpy float64; the only float64 conversions
    are per-tensor in extract_weights() and on the [SEQ,HIDDEN] embedding output,
    which are tiny. So we never hold the 8B model in float64."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype="auto").to(DEV).eval()
    return model.model.embed_tokens, model.model.layers[0], tok

def load_full(dtype="auto"):
    """Return (embed_tokens, model, tokenizer) with ALL decoder layers reachable
    via model.model.layers[l]. `dtype` forwards to torch_dtype; use "auto" (native
    bf16) for weight extraction (bf16 -> float64 is exact, so extracted weights are
    byte-identical to the layer0 committed fixtures) or torch.float32 for a tighter
    HF cross-check forward (float32 vs float64 is only rounding drift, a cleaner
    guard for the 32-layer chain than bf16). CPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype).to(DEV).eval()
    return model.model.embed_tokens, model, tok


def extract_weights(layer):
    """HF LlamaDecoderLayer → dict of numpy float64 weights in [in, out] form."""
    def T(lin):  # HF stores [out, in]; we want [in, out]
        return lin.weight.detach().to(DT).cpu().numpy().T.astype(np.float64).copy()
    a, m = layer.self_attn, layer.mlp
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM))
    return {
        "W_q": T(a.q_proj), "W_k": T(a.k_proj), "W_v": T(a.v_proj), "W_o": T(a.o_proj),
        "W_gate": T(m.gate_proj), "W_up": T(m.up_proj), "W_down": T(m.down_proj),
        "rms_in_gamma":   layer.input_layernorm.weight.detach().to(DT).cpu().numpy().astype(np.float64),
        "rms_post_gamma": layer.post_attention_layernorm.weight.detach().to(DT).cpu().numpy().astype(np.float64),
        "rope_inv_freq":  inv_freq,
    }

# ── float64 reference ops (the "correct answers") ──────────────────────────
def rmsnorm(x, gamma, eps=RMS_EPS):
    # x: [S, H]. No mean-centering.
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * gamma

def silu(x):
    return x / (1.0 + np.exp(-x))

def _llama3_scaled_inv_freq(inv_freq, rs):
    """float64 mirror of HF modeling_rope_utils._compute_llama3_parameters
    (llama3-type rope_scaling, e.g. Llama-3.1/3.2): frequencies with wavelength
    above low_freq_wavelen are divided by `factor`, below high_freq_wavelen are
    kept, and the band in between is linearly smoothed."""
    factor = rs["factor"]
    low_freq_factor = rs["low_freq_factor"]
    high_freq_factor = rs["high_freq_factor"]
    old_context_len = rs["original_max_position_embeddings"]

    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor

    wavelen = 2.0 * np.pi / inv_freq
    # wavelen < high_freq_wavelen: do nothing; wavelen > low_freq_wavelen: /factor
    inv_freq_llama = np.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
    # otherwise: interpolate between the two, using a smooth factor
    smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor)
    smoothed_inv_freq = ((1 - smooth_factor) * inv_freq_llama / factor
                         + smooth_factor * inv_freq_llama)
    is_medium_freq = ~(wavelen < high_freq_wavelen) & ~(wavelen > low_freq_wavelen)
    return np.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)

def rope_cos_sin(seq_len, inv_freq, rope_scaling="config"):
    # angles[p, i] = p * inv_freq[i]; returns cos/sin of shape [S, HEAD_DIM].
    # rope_scaling: "config" (default) = use the model config's ROPE_SCALING
    # (None for Llama-3-8B -> unchanged behavior); or pass a dict / None.
    if rope_scaling == "config":
        rope_scaling = ROPE_SCALING
    if rope_scaling is not None:
        inv_freq = _llama3_scaled_inv_freq(
            np.asarray(inv_freq, dtype=np.float64), rope_scaling)
    pos = np.arange(seq_len, dtype=np.float64)[:, None]            # [S,1]
    ang = pos * inv_freq[None, :]                                  # [S, HEAD_DIM/2]
    ang = np.concatenate([ang, ang], axis=-1)                      # [S, HEAD_DIM]
    return np.cos(ang), np.sin(ang)

def apply_rope(x, cos, sin):
    # x: [S, n_heads, HEAD_DIM]; rotate_half convention (HF Llama).
    half = HEAD_DIM // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = np.concatenate([-x2, x1], axis=-1)                       # [S, n_heads, HEAD_DIM]
    return x * cos[:, None, :] + rot * sin[:, None, :]

def layer0_forward(x, w, capture=None):
    """x: [S, H] float64. Faithful Llama-3 layer-0. If capture is a dict, fill
    it with every block's input/output tensor. Returns layer output [S, H]."""
    S = x.shape[0]
    cap = capture if capture is not None else {}
    # --- attention ---
    h = rmsnorm(x, w["rms_in_gamma"]); cap["rmsnorm1_out"] = h
    q = (h @ w["W_q"]).reshape(S, N_HEADS,    HEAD_DIM); cap["rope_q_in"] = q
    k = (h @ w["W_k"]).reshape(S, N_KV_HEADS, HEAD_DIM); cap["rope_k_in"] = k
    v = (h @ w["W_v"]).reshape(S, N_KV_HEADS, HEAD_DIM)
    cos, sin = rope_cos_sin(S, w["rope_inv_freq"])
    q = apply_rope(q, cos, sin); cap["rope_q"] = q
    k = apply_rope(k, cos, sin); cap["rope_k"] = k
    # GQA: each kv head shared by N_HEADS/N_KV_HEADS = 4 query heads
    rep = N_HEADS // N_KV_HEADS
    k = np.repeat(k, rep, axis=1); v = np.repeat(v, rep, axis=1)   # [S,32,HEAD_DIM]
    # scores [n_heads, S, S] with causal mask
    qh = q.transpose(1, 0, 2); kh = k.transpose(1, 0, 2); vh = v.transpose(1, 0, 2)
    scores = (qh @ kh.transpose(0, 2, 1)) / np.sqrt(HEAD_DIM)      # [32,S,S]
    causal = np.triu(np.full((S, S), -1e30, dtype=np.float64), k=1)
    scores = scores + causal[None]; cap["scores"] = scores
    scores = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(scores); attn = e / e.sum(axis=-1, keepdims=True); cap["softmax"] = attn
    ctx = (attn @ vh).transpose(1, 0, 2).reshape(S, HIDDEN)        # [S,H]
    attn_out = ctx @ w["W_o"]; cap["attn_out"] = attn_out
    x = x + attn_out; cap["post_res1"] = x
    # --- mlp (SwiGLU) ---
    h2 = rmsnorm(x, w["rms_post_gamma"]); cap["rmsnorm2_out"] = h2
    gate = h2 @ w["W_gate"]; cap["gate"] = gate
    up   = h2 @ w["W_up"];   cap["up"] = up
    sw = silu(gate) * up; cap["swiglu"] = sw
    ffn = sw @ w["W_down"]; cap["ffn_out"] = ffn
    x = x + ffn; cap["layer_out"] = x
    return x
