"""P2 low-cost text feature dictionary aligned with each model's real tokenizer and text_encoder."""

from __future__ import annotations

import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from anisotropy_mem.config import MODEL_SPECS, PROMPTS_DIR, load_prompts
from experiments.night05.common import (
    anon_id,
    atomic_write_json,
    sha256_text,
    strict_load_json,
    utc_now_iso,
)

# Exact 12 pre-specified features in fixed order (Night05 §5 P2)
FEATURE_NAMES_12: List[str] = [
    "eff_content_len",
    "is_truncated",
    "unique_tok_ratio",
    "punct_ratio",
    "digit_ratio",
    "eos_l2_dist",
    "eos_cos_dist",
    "content_pool_l2_dist",
    "seq_diff_rms",
    "dir_concentration",
    "centered_rms",
    "adj_cos_mean",
]

_PUNCT_SET = set(string.punctuation)


@torch.no_grad()
def encode_and_extract_single_prompt(
    pipe,
    prompt: str,
    empty_emb: torch.Tensor,
    empty_eos: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, np.ndarray, Dict[str, float]]:
    """Run real tokenizer + text_encoder ONCE, returning (cond_emb [1,L,D], feat_12 float64, diag_dict).

    Used identically for offline precomputation AND online E2E latency benchmarking.
    """
    tok_obj = pipe.tokenizer
    max_len = int(tok_obj.model_max_length)
    use_mask = bool(getattr(pipe.text_encoder.config, "use_attention_mask", False))

    # Full un-truncated ids ONLY for truncation flag (structure ratios use visible truncated text!)
    full_ids = tok_obj.encode(prompt, add_special_tokens=True, truncation=False)
    is_trunc = 1.0 if len(full_ids) > max_len else 0.0

    tok = tok_obj(
        prompt,
        padding="max_length",
        max_length=max_len,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tok.input_ids.to(device)
    attn_mask = tok.attention_mask.to(device) if use_mask else None
    emb_raw = pipe.text_encoder(input_ids, attention_mask=attn_mask)[0]
    cond_emb = emb_raw.to(dtype=pipe.unet.dtype, device=device)

    # Extract valid token positions from tokenizer output (CPU scalar list)
    ids_cpu = tok.input_ids[0].tolist()
    mask_cpu = tok.attention_mask[0].tolist()
    bos_id = tok_obj.bos_token_id
    eos_id = tok_obj.eos_token_id

    # Valid non-padding positions: up to and including first EOS (or attention_mask==1)
    valid_len = int(sum(1 for m in mask_cpu if m == 1))
    valid_len = max(2, min(valid_len, max_len))
    # Locate first EOS after index 0
    eos_pos = valid_len - 1
    for idx in range(1, valid_len):
        if ids_cpu[idx] == eos_id:
            eos_pos = idx
            break
    content_ids = [ids_cpu[i] for i in range(1, eos_pos)]
    eff_content_len = len(content_ids)

    # Visible decoded text for punct/digit ratios (depends ONLY on visible truncated token IDs -> tail-invariant!)
    vis_text = tok_obj.decode(content_ids, skip_special_tokens=True) if eff_content_len > 0 else ""
    vis_chars = len(vis_text)
    if vis_chars > 0:
        punct_ratio = sum(1 for ch in vis_text if ch in _PUNCT_SET) / vis_chars
        digit_ratio = sum(1 for ch in vis_text if ch.isdigit()) / vis_chars
    else:
        punct_ratio = 0.0
        digit_ratio = 0.0
    unique_tok_ratio = (len(set(content_ids)) / eff_content_len) if eff_content_len > 0 else 0.0

    # Hidden-state geometry in float32 on GPU (minimal scalar transfer at the end)
    h = cond_emb[0].float()          # [L, D]
    h_empty = empty_emb[0].float()   # [L, D]
    e_empty = empty_eos.float()      # [D]
    h_eos = h[eos_pos]               # [D]

    eos_l2 = torch.linalg.norm(h_eos - e_empty)
    denom_cos = (torch.linalg.norm(h_eos) * torch.linalg.norm(e_empty)).clamp_min(1e-8)
    eos_cos_dist = 1.0 - torch.dot(h_eos, e_empty) / denom_cos

    if eff_content_len > 0:
        hc = h[1:eos_pos]  # [M, D]
        hc_mean = hc.mean(dim=0)
        content_pool_l2 = torch.linalg.norm(hc_mean - e_empty)
        hc_unit = hc / torch.linalg.norm(hc, dim=-1, keepdim=True).clamp_min(1e-8)
        dir_conc = torch.linalg.norm(hc_unit.mean(dim=0))
        if eff_content_len > 1:
            centered_rms = torch.sqrt(torch.mean((hc - hc_mean) ** 2))
            adj_cos = torch.mean(torch.sum(hc_unit[:-1] * hc_unit[1:], dim=-1))
        else:
            centered_rms = torch.tensor(0.0, device=device)
            adj_cos = torch.tensor(1.0, device=device)
    else:
        content_pool_l2 = eos_l2
        dir_conc = torch.tensor(1.0, device=device)
        centered_rms = torch.tensor(0.0, device=device)
        adj_cos = torch.tensor(1.0, device=device)

    valid_end = eos_pos + 1
    diff_valid = h[:valid_end] - h_empty[:valid_end]
    seq_diff_rms = torch.sqrt(torch.mean(diff_valid ** 2))

    # Full-sequence pooling diagnostic (negative control for padding sensitivity)
    full_pool_l2 = torch.linalg.norm(h.mean(dim=0) - h_empty.mean(dim=0))
    eos_norm = torch.linalg.norm(h_eos)

    scalars = torch.stack([
        eos_l2, eos_cos_dist, content_pool_l2, seq_diff_rms,
        dir_conc, centered_rms, adj_cos, full_pool_l2, eos_norm,
    ]).cpu().numpy().astype(np.float64)

    feat_12 = np.array([
        float(eff_content_len),
        float(is_trunc),
        float(unique_tok_ratio),
        float(punct_ratio),
        float(digit_ratio),
        float(scalars[0]),
        float(scalars[1]),
        float(scalars[2]),
        float(scalars[3]),
        float(scalars[4]),
        float(scalars[5]),
        float(scalars[6]),
    ], dtype=np.float64)

    diag = {
        "full_seq_pool_l2": float(scalars[7]),
        "eos_norm": float(scalars[8]),
        "raw_char_len": float(len(prompt)),
        "vis_char_len": float(vis_chars),
        "full_tok_len": float(len(full_ids)),
    }
    return cond_emb, feat_12, diag


@torch.no_grad()
def get_empty_prompt_reference(pipe, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode empty string '' once and return (empty_emb [1,L,D], empty_eos [D])."""
    tok_obj = pipe.tokenizer
    max_len = int(tok_obj.model_max_length)
    use_mask = bool(getattr(pipe.text_encoder.config, "use_attention_mask", False))
    tok = tok_obj("", padding="max_length", max_length=max_len, truncation=True, return_tensors="pt")
    attn_mask = tok.attention_mask.to(device) if use_mask else None
    emb = pipe.text_encoder(tok.input_ids.to(device), attention_mask=attn_mask)[0].to(dtype=pipe.unet.dtype, device=device)
    ids_cpu = tok.input_ids[0].tolist()
    eos_id = tok_obj.eos_token_id
    eos_pos = 1
    for i in range(1, len(ids_cpu)):
        if ids_cpu[i] == eos_id:
            eos_pos = i
            break
    return emb, emb[0, eos_pos].clone()


def extract_and_cache_all_text_features(
    pipe,
    model: str,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Extract and cache 12-dim text features + negative controls for old prompts and all 3 external domains."""
    feat_dir = out_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    npz_path = feat_dir / f"text_features_{model}.npz"
    meta_path = feat_dir / f"text_features_{model}.meta.json"
    if npz_path.exists() and meta_path.exists():
        return strict_load_json(meta_path)

    empty_emb, empty_eos = get_empty_prompt_reference(pipe, device)

    mem_prompts = load_prompts(PROMPTS_DIR / ("sd2_mem.txt" if model == "sd20" else "sd1_mem.txt"))
    nmem_prompts = load_prompts(PROMPTS_DIR / ("sd2_nmem.txt" if model == "sd20" else "sd1_nmem.txt"))

    def _run_list(prompts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        f_arr = np.empty((len(prompts), len(FEATURE_NAMES_12)), dtype=np.float64)
        d_arr = np.empty((len(prompts), 5), dtype=np.float64)
        for i, p in enumerate(prompts):
            _, f12, dg = encode_and_extract_single_prompt(pipe, p, empty_emb, empty_eos, device)
            f_arr[i] = f12
            d_arr[i] = [dg["full_seq_pool_l2"], dg["eos_norm"], dg["raw_char_len"], dg["vis_char_len"], dg["full_tok_len"]]
        return f_arr, d_arr

    f_mem, d_mem = _run_list(mem_prompts)
    f_nmem, d_nmem = _run_list(nmem_prompts)

    save_dict: Dict[str, np.ndarray] = {
        "feature_names": np.array(FEATURE_NAMES_12, dtype="<U32"),
        "old_mem_X": f_mem,
        "old_mem_diag": d_mem,
        "old_nmem_X": f_nmem,
        "old_nmem_diag": d_nmem,
    }

    ext_dir = out_dir / "data_external"
    for dom in ("G", "D", "COCO"):
        items = strict_load_json(ext_dir / f"source_{dom}.json")
        cal_p = [it["prompt"] for it in items if it["split"] == "cal"]
        tst_p = [it["prompt"] for it in items if it["split"] == "test"]
        fc, dc = _run_list(cal_p)
        ft, dt = _run_list(tst_p)
        save_dict[f"ext_{dom}_cal_X"] = fc
        save_dict[f"ext_{dom}_cal_diag"] = dc
        save_dict[f"ext_{dom}_test_X"] = ft
        save_dict[f"ext_{dom}_test_diag"] = dt

    # Negative control: truncated-tail equivalence check on 10 truncated prompts (same visible token IDs, altered tail)
    g_items = strict_load_json(ext_dir / "source_G.json")
    trunc_prompts = [it["prompt"] for it in g_items if it[f"{model}_trunc"]][:10]
    max_diff_no_trunc = 0.0
    max_diff_with_trunc = 0.0
    for tp in trunc_prompts:
        _, f_orig, _ = encode_and_extract_single_prompt(pipe, tp, empty_emb, empty_eos, device)
        _, f_alt, _ = encode_and_extract_single_prompt(pipe, tp + " extra tail tokens that get truncated away completely 12345 !!!", empty_emb, empty_eos, device)
        diff = np.abs(f_orig - f_alt)
        max_diff_with_trunc = max(max_diff_with_trunc, float(diff.max()))
        max_diff_no_trunc = max(max_diff_no_trunc, float(np.delete(diff, 1).max()))

    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **save_dict)
    tmp_npz.replace(npz_path)

    meta = {
        "utc": utc_now_iso(),
        "model": model,
        "feature_names": FEATURE_NAMES_12,
        "n_old_mem": len(mem_prompts),
        "n_old_nmem": len(nmem_prompts),
        "trunc_tail_neg_ctrl_n": len(trunc_prompts),
        "trunc_tail_max_abs_diff_all12": round(max_diff_with_trunc, 8),
        "trunc_tail_max_abs_diff_no_trunc_flag": round(max_diff_no_trunc, 8),
        "eos_norm_std_old_nmem": round(float(d_nmem[:, 1].std()), 6),
        "npz_file": npz_path.name,
    }
    atomic_write_json(meta_path, meta)
    return meta
