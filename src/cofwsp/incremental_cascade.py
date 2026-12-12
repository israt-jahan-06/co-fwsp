"""Single-pass incremental layer-by-layer cascade and 0-extra-pass StopGate compiler."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from cofwsp.linalg import activation_covariance


@dataclass(frozen=True)
class SequenceMeta:
    """Per-sequence token indices for Causal Circuit-3 alignment and StopGate boundaries."""

    seq_ids: list[int]
    resp_start: int
    resp_len_c3: int
    stop_pos_dict: dict[str, int]
    punct_positions: dict[str, list[int]]


@dataclass
class UnifiedBuffers:
    """Micro-batched CPU-cached sequences for all 5 disjoint compiler slices."""

    slices: dict[str, list[dict[str, Any]]]
    gate_tokens: list[str]
    vocab: dict[str, int]
    pad_token_id: int


@dataclass
class IncrementalCompileResult:
    """Outputs and diagnostics from incremental_cascade_compile."""

    casc_layers: dict[str, Tensor]
    delta_lm_post: Tensor
    gate_post_meta: dict[str, dict[str, float]]
    compile_s: float
    peak_vram_mb: float
    drifts: dict[str, float]


def resolve_module(model: torch.nn.Module, module_name: str) -> torch.nn.Module:
    """Resolve a dotted attribute path on a PyTorch module."""
    module: Any = model
    for part in module_name.split("."):
        module = getattr(module, part)
    return module


@contextmanager
def in_place_patch_dict(model: torch.nn.Module, deltas_by_name: Mapping[str, Tensor]):
    """Temporarily add weight deltas in-place and restore exact backups on exit."""
    backups: list[tuple[torch.nn.Parameter, Tensor]] = []
    try:
        with torch.no_grad():
            for name, delta in deltas_by_name.items():
                weight = resolve_module(model, name).weight
                backups.append((weight, weight.detach().to("cpu", copy=True)))
                weight.add_(torch.as_tensor(delta, dtype=weight.dtype, device=weight.device))
        yield
    finally:
        with torch.no_grad():
            for weight, backup in backups:
                weight.copy_(backup.to(device=weight.device, dtype=weight.dtype))


def protected_fisher_gate_with_survival(
    hplus: Tensor,
    hminus: Tensor,
    *,
    beta: float = 0.05,
    rank: int = 128,
) -> tuple[Tensor, float]:
    """Compute unit-norm Protected FisherGate direction and signal survival ratio."""
    hp = torch.as_tensor(hplus, dtype=torch.float32)
    hm = torch.as_tensor(hminus, dtype=torch.float32)
    cov = activation_covariance(hm, shrinkage=beta)
    delta = hp.mean(dim=0) - hm.mean(dim=0)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    cov_inv = (eigenvectors * eigenvalues.clamp_min(1e-6).reciprocal()) @ eigenvectors.transpose(0, 1)
    vf = cov_inv @ delta
    _, _, vh = torch.linalg.svd(hm, full_matrices=False)
    ur = vh[: min(rank, vh.shape[0])].transpose(0, 1)
    d_proj = vf - ur @ (ur.transpose(0, 1) @ vf)
    survival = float((d_proj.norm() / vf.norm().clamp_min(1e-12)).item())
    unit_dir = d_proj / d_proj.norm().clamp_min(1e-12)
    return unit_dir, survival


def protected_ridge_delta(
    h_sft: Tensor,
    h0: Tensor,
    y_target: Tensor,
    y_base: Tensor,
    *,
    mu: float = 120.0,
    beta: float = 0.05,
    rank_cap: int | None = 32,
    solve_device: torch.device | str | None = None,
) -> Tensor:
    """Solve in float32 for low-rank-capped DeltaW [out_dim, in_dim] mapping h_sft -> (y_target - y_base)."""
    dev = torch.device(solve_device) if solve_device is not None else h_sft.device
    hs = torch.as_tensor(h_sft, dtype=torch.float32, device=dev)
    hb = torch.as_tensor(h0, dtype=torch.float32, device=dev)
    delta_y = (
        torch.as_tensor(y_target, dtype=torch.float32, device=dev)
        - torch.as_tensor(y_base, dtype=torch.float32, device=dev)
    )
    if hs.shape[0] != delta_y.shape[0]:
        raise ValueError(f"sample count mismatch: h_sft={hs.shape[0]} vs delta_y={delta_y.shape[0]}")
    cs = (hs.transpose(0, 1) @ hs) / hs.shape[0]
    c0 = (hb.transpose(0, 1) @ hb) / hb.shape[0]
    gamma = beta * c0.trace() / c0.shape[0]
    rhs = (hs.transpose(0, 1) @ delta_y) / hs.shape[0]
    lhs = cs + mu * c0 + gamma * torch.eye(cs.shape[0], dtype=torch.float32, device=dev)
    delta_w = torch.linalg.solve(lhs, rhs).transpose(0, 1)
    if rank_cap is not None and 0 < rank_cap < min(delta_w.shape):
        u, s, vh = torch.linalg.svd(delta_w, full_matrices=False)
        delta_w = (u[:, :rank_cap] * s[:rank_cap]) @ vh[:rank_cap, :]
    return delta_w.to("cpu")


def make_position_ids(attention_mask: Tensor) -> Tensor:
    """Compute left-padding-safe position IDs starting at 0 for the first real token."""
    pos_ids = attention_mask.long().cumsum(dim=-1) - 1
    return pos_ids.masked_fill(attention_mask == 0, 0)


def make_4d_causal_mask(attention_mask: Tensor, dtype: torch.dtype) -> Tensor:
    """Build [B, 1, T, T] additive causal+padding mask with diagonal unmasked on pad rows."""
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    neg_inf = torch.finfo(dtype).min
    causal = torch.triu(
        torch.full((seq_len, seq_len), neg_inf, dtype=dtype, device=device),
        diagonal=1,
    )
    mask = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, seq_len, seq_len).clone()
    pad_keys = (attention_mask == 0).unsqueeze(1).unsqueeze(1)  # [B, 1, 1, T]
    mask.masked_fill_(pad_keys, neg_inf)
    diag = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
    mask.masked_fill_(diag, 0.0)
    return mask


def compute_position_embeddings(
    model: torch.nn.Module,
    hidden_states: Tensor,
    position_ids: Tensor,
) -> Any | None:
    """Compute rotary position embeddings from model.model.rotary_emb if available."""
    core = getattr(model, "model", model)
    rotary = getattr(core, "rotary_emb", None)
    if rotary is None:
        return None
    try:
        return rotary(hidden_states, position_ids)
    except TypeError:
        return rotary(hidden_states, seq_len=position_ids.shape[-1])


def _layer_accepts_kwarg(layer: torch.nn.Module, name: str) -> bool:
    try:
        params = inspect.signature(layer.forward).parameters
        return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        return False


def step_layers(
    model: torch.nn.Module,
    hidden_states: Tensor,
    attention_mask: Tensor,
    start_layer: int,
    end_layer: int,
) -> Tensor:
    """Step hidden_states through model.model.layers[start_layer:end_layer]."""
    if start_layer >= end_layer:
        return hidden_states
    core = getattr(model, "model", model)
    layers = core.layers
    pos_ids = make_position_ids(attention_mask)
    mask4d = make_4d_causal_mask(attention_mask, hidden_states.dtype)
    pos_emb = compute_position_embeddings(model, hidden_states, pos_ids)

    x = hidden_states
    for layer_idx in range(start_layer, end_layer):
        layer = layers[layer_idx]
        kwargs: dict[str, Any] = {
            "attention_mask": mask4d,
            "position_ids": pos_ids,
        }
        if pos_emb is not None and _layer_accepts_kwarg(layer, "position_embeddings"):
            kwargs["position_embeddings"] = pos_emb
        if _layer_accepts_kwarg(layer, "use_cache"):
            kwargs["use_cache"] = False
        out = layer(x, **kwargs)
        x = out[0] if isinstance(out, tuple) else out
    return x


def _find_punctuation_positions(token_ids: Sequence[int], vocab: Mapping[str, int], limit: int) -> list[int]:
    punct_ids = {
        tid for tok, tid in vocab.items()
        if any(ch in tok for ch in (".", "?", "!", "\n", "Ċ"))
    }
    return [i for i, tid in enumerate(token_ids[:limit]) if tid in punct_ids]


def _encode_sft_examples(
    tokenizer: Any,
    fmt_spec: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    gate_tokens: Sequence[str],
    *,
    max_len: int = 384,
    max_c3_tokens: int = 48,
) -> list[SequenceMeta]:
    vocab = tokenizer.get_vocab()
    eos_id = tokenizer.eos_token_id
    gate_ids = {tok: vocab[tok] for tok in gate_tokens if tok in vocab}
    encoded: list[SequenceMeta] = []

    for ex in examples:
        prompt = fmt_spec["prompt_fn"](ex, p=False)
        resp = fmt_spec["resp_fn"](ex)
        pids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        rids = tokenizer(resp, add_special_tokens=False)["input_ids"]
        if not pids or not rids:
            continue

        # Keep full response tail (true final token) by trimming prompt if total > max_len
        if len(pids) + len(rids) > max_len:
            keep_p = max(16, max_len - len(rids))
            if keep_p < len(pids):
                pids = pids[-keep_p:]
            if len(pids) + len(rids) > max_len:
                rids = rids[-(max_len - len(pids)) :]
                if not rids:
                    continue

        seq_ids = pids + rids
        resp_start = len(pids)
        resp_len_c3 = min(len(rids), max_c3_tokens)

        stop_pos_dict: dict[str, int] = {}
        punct_positions: dict[str, list[int]] = {}
        for tok in gate_tokens:
            tid = gate_ids.get(tok, eos_id)
            if tid in rids:
                j = rids.index(tid)
                stop_idx = resp_start + j - 1
            else:
                stop_idx = len(seq_ids) - 1
            if stop_idx < 1:
                continue
            stop_pos_dict[tok] = stop_idx
            punct_positions[tok] = _find_punctuation_positions(seq_ids, vocab, stop_idx)

        encoded.append(
            SequenceMeta(
                seq_ids=seq_ids,
                resp_start=resp_start,
                resp_len_c3=resp_len_c3,
                stop_pos_dict=stop_pos_dict,
                punct_positions=punct_positions,
            )
        )
    return encoded


def _pack_micro_batches(
    metas: Sequence[SequenceMeta],
    pad_token_id: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    batches: list[dict[str, Any]] = []
    for start in range(0, len(metas), batch_size):
        chunk = list(metas[start : start + batch_size])
        mlen = max(len(m.seq_ids) for m in chunk)
        bsz = len(chunk)
        input_ids = torch.full((bsz, mlen), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, mlen), dtype=torch.long)
        pad_offsets: list[int] = []
        for idx, meta in enumerate(chunk):
            slen = len(meta.seq_ids)
            offset = mlen - slen
            pad_offsets.append(offset)
            input_ids[idx, offset:] = torch.tensor(meta.seq_ids, dtype=torch.long)
            attention_mask[idx, offset:] = 1
        batches.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "pad_offsets": pad_offsets,
                "metas": chunk,
                "hidden": None,
            }
        )
    return batches


def _pack_text_micro_batches(
    tokenizer: Any,
    texts: Sequence[str],
    batch_size: int,
    *,
    max_len: int = 256,
) -> list[dict[str, Any]]:
    pad_id = tokenizer.pad_token_id
    batches: list[dict[str, Any]] = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        batches.append(
            {
                "input_ids": enc["input_ids"].cpu(),
                "attention_mask": enc["attention_mask"].cpu(),
                "hidden": None,
            }
        )
    return batches


def build_unified_buffers(
    tokenizer: Any,
    fmt_spec: Mapping[str, Any],
    sft_fit_examples: Sequence[Mapping[str, Any]],
    sft_val_examples: Sequence[Mapping[str, Any]],
    bg_fit_chunks: Sequence[str],
    bg_val_chunks: Sequence[str],
    ppl_val_chunks: Sequence[str],
    *,
    batch_size: int = 8,
    max_sft_len: int = 384,
    max_bg_len: int = 256,
    max_c3_tokens: int = 48,
) -> UnifiedBuffers:
    """Tokenize and micro-batch all 5 disjoint slices for single-pass incremental compilation."""
    vocab = tokenizer.get_vocab()
    raw_gates = fmt_spec.get("gate_tokens") or []
    gate_tokens = [tok for tok in raw_gates if tok in vocab]
    if not gate_tokens:
        eos_tok = getattr(tokenizer, "eos_token", None)
        if eos_tok and eos_tok in vocab:
            gate_tokens = [eos_tok]
        else:
            # Fallback for custom minimal tokenizers: pick token string matching eos_token_id
            for k, v in vocab.items():
                if v == tokenizer.eos_token_id:
                    gate_tokens = [k]
                    break

    sft_fit_meta = _encode_sft_examples(
        tokenizer, fmt_spec, sft_fit_examples, gate_tokens, max_len=max_sft_len, max_c3_tokens=max_c3_tokens
    )
    sft_val_meta = _encode_sft_examples(
        tokenizer, fmt_spec, sft_val_examples, gate_tokens, max_len=max_sft_len, max_c3_tokens=max_c3_tokens
    )
    pad_id = tokenizer.pad_token_id

    return UnifiedBuffers(
        slices={
            "sft_fit": _pack_micro_batches(sft_fit_meta, pad_id, batch_size),
            "sft_val": _pack_micro_batches(sft_val_meta, pad_id, batch_size),
            "bg_fit": _pack_text_micro_batches(tokenizer, bg_fit_chunks, batch_size, max_len=max_bg_len),
            "bg_val": _pack_text_micro_batches(tokenizer, bg_val_chunks, batch_size, max_len=max_bg_len),
            "ppl_val": _pack_text_micro_batches(tokenizer, ppl_val_chunks, batch_size, max_len=max_bg_len),
        },
        gate_tokens=gate_tokens,
        vocab=vocab,
        pad_token_id=pad_id,
    )


@torch.inference_mode()
def capture_teacher_targets(
    model: torch.nn.Module,
    tokenizer: Any,
    fmt_spec: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    target_layers: Sequence[int],
    *,
    target_submodule: str = "self_attn.o_proj",
    batch_size: int = 8,
    max_c3_tokens: int = 48,
) -> dict[int, Tensor]:
    """One-time pass of prompted few-shot teacher sequences through frozen W_0."""
    device = next(model.parameters()).device
    y_teach: dict[int, list[Tensor]] = {l: [] for l in target_layers}
    cur_out: dict[int, Tensor] = {}
    handles = []

    for l in target_layers:
        mod = resolve_module(model, f"model.layers.{l}.{target_submodule}")

        def _make_hook(lid: int):
            def _hk(_mod, _inp, res):
                out = res[0] if isinstance(res, tuple) else res
                cur_out[lid] = out.detach().to("cpu", dtype=torch.float16)
            return _hk

        handles.append(mod.register_forward_hook(_make_hook(l)))

    items: list[tuple[list[int], int]] = []
    for ex in examples:
        pids = tokenizer(fmt_spec["prompt_fn"](ex, p=True), add_special_tokens=False)["input_ids"][-896:]
        rids = tokenizer(fmt_spec["resp_fn"](ex), add_special_tokens=False)["input_ids"][:max_c3_tokens]
        if pids and rids:
            items.append((pids + rids, len(rids)))

    pad_id = tokenizer.pad_token_id
    try:
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            mlen = max(len(seq) for seq, _ in batch)
            iids = torch.full((len(batch), mlen), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), mlen), dtype=torch.long, device=device)
            for idx, (seq, _) in enumerate(batch):
                iids[idx, mlen - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[idx, mlen - len(seq) :] = 1
            cur_out.clear()
            model(input_ids=iids, attention_mask=mask, use_cache=False)
            for l in target_layers:
                for idx, (_, rlen) in enumerate(batch):
                    s_idx = max(0, mlen - rlen - 1)
                    e_idx = mlen - 1
                    y_teach[l].append(cur_out[l][idx, s_idx:e_idx])
    finally:
        for h in handles:
            h.remove()

    return {l: torch.cat(y_teach[l], dim=0) for l in target_layers}


def _select_negative_indices(meta: SequenceMeta, tok: str) -> list[int]:
    stop_idx = meta.stop_pos_dict[tok]
    hard = meta.punct_positions.get(tok, [])[:6]
    unif = np.linspace(0, stop_idx - 1, min(8, stop_idx)).astype(int).tolist()
    return sorted(set(hard + unif))


@torch.inference_mode()
def incremental_cascade_compile(
    model: torch.nn.Module,
    tokenizer: Any,
    fmt_spec: Mapping[str, Any],
    sft_fit_examples: Sequence[Mapping[str, Any]],
    sft_val_examples: Sequence[Mapping[str, Any]],
    bg_fit_chunks: Sequence[str],
    bg_val_chunks: Sequence[str],
    ppl_val_chunks: Sequence[str],
    target_layers: Sequence[int],
    *,
    target_submodule: str = "self_attn.o_proj",
    mu: float = 120.0,
    beta: float = 0.05,
    rank_cap: int | None = 32,
    stop_rank: int = 128,
    max_c3_examples: int = 64,
    max_c3_tokens: int = 48,
    batch_size: int = 8,
    restore_weights: bool = True,
    precomputed_teacher_targets: Mapping[int, Tensor] | None = None,
) -> IncrementalCompileResult:
    """Single-pass incremental layer-by-layer cascade + 0-extra-pass StopGate compiler."""
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    sorted_layers = sorted(int(l) for l in target_layers)
    core = getattr(model, "model", model)
    num_layers = len(core.layers)

    c3_fit_examples = list(sft_fit_examples[: min(max_c3_examples, len(sft_fit_examples))])
    if precomputed_teacher_targets is not None:
        y_teach = dict(precomputed_teacher_targets)
    else:
        y_teach = capture_teacher_targets(
            model,
            tokenizer,
            fmt_spec,
            c3_fit_examples,
            sorted_layers,
            target_submodule=target_submodule,
            batch_size=batch_size,
            max_c3_tokens=max_c3_tokens,
        )

    buffers = build_unified_buffers(
        tokenizer,
        fmt_spec,
        sft_fit_examples,
        sft_val_examples,
        bg_fit_chunks,
        bg_val_chunks,
        ppl_val_chunks,
        batch_size=batch_size,
        max_c3_tokens=max_c3_tokens,
    )

    # Step 2: Embed all 5 slices & step through layers [0 : l_0]
    first_layer = sorted_layers[0] if sorted_layers else num_layers
    for slice_batches in buffers.slices.values():
        for mb in slice_batches:
            iids = mb["input_ids"].to(device)
            mask = mb["attention_mask"].to(device)
            x = core.embed_tokens(iids)
            x = step_layers(model, x, mask, 0, first_layer)
            mb["hidden"] = x.detach().to("cpu")

    # Step 3: Incremental layer-by-layer compilation
    casc_layers: dict[str, Tensor] = {}
    drifts: dict[str, float] = {}
    c3_count = len(c3_fit_examples)
    orig_backups: dict[str, Tensor] = {}

    try:
        for idx_l, l_cur in enumerate(sorted_layers):
            mod_name = f"model.layers.{l_cur}.{target_submodule}"
            target_mod = resolve_module(model, mod_name)
            orig_backups[mod_name] = target_mod.weight.detach().to("cpu", copy=True)

            cap_in: list[Tensor] = []
            cap_out: list[Tensor] = []

            def _hook(_m, inp, res):
                out = res[0] if isinstance(res, tuple) else res
                cap_in.append(inp[0].detach().to("cpu", dtype=torch.float16))
                cap_out.append(out.detach().to("cpu", dtype=torch.float16))

            handle = target_mod.register_forward_hook(_hook)
            sft_in_list: list[Tensor] = []
            sft_out_list: list[Tensor] = []
            bg_in_list: list[Tensor] = []
            seen_c3 = 0

            try:
                for mb in buffers.slices["sft_fit"]:
                    if seen_c3 >= c3_count:
                        break
                    cap_in.clear()
                    cap_out.clear()
                    x = mb["hidden"].to(device)
                    mask = mb["attention_mask"].to(device)
                    step_layers(model, x, mask, l_cur, l_cur + 1)
                    for i, meta in enumerate(mb["metas"]):
                        if seen_c3 >= c3_count:
                            break
                        offset = mb["pad_offsets"][i]
                        s_pos = max(0, offset + meta.resp_start - 1)
                        e_pos = s_pos + meta.resp_len_c3
                        sft_in_list.append(cap_in[0][i, s_pos:e_pos])
                        sft_out_list.append(cap_out[0][i, s_pos:e_pos])
                        seen_c3 += 1

                for mb in buffers.slices["bg_fit"]:
                    cap_in.clear()
                    cap_out.clear()
                    x = mb["hidden"].to(device)
                    mask = mb["attention_mask"].to(device)
                    step_layers(model, x, mask, l_cur, l_cur + 1)
                    bx = cap_in[0]
                    bmask = mb["attention_mask"]
                    for i in range(bx.shape[0]):
                        valid = bx[i, bmask[i] == 1]
                        if valid.shape[0] > 0:
                            sel = np.linspace(0, valid.shape[0] - 1, min(48, valid.shape[0])).astype(int)
                            bg_in_list.append(valid[sel])
            finally:
                handle.remove()

            cur_in = torch.cat(sft_in_list, dim=0)
            cur_out = torch.cat(sft_out_list, dim=0)
            cur_bg = torch.cat(bg_in_list, dim=0)
            delta_l = protected_ridge_delta(
                cur_in,
                cur_bg,
                y_teach[l_cur],
                cur_out,
                mu=mu,
                beta=beta,
                rank_cap=rank_cap,
                solve_device=device,
            )
            casc_layers[mod_name] = delta_l
            drifts[mod_name] = float(
                (torch.linalg.norm(delta_l.float() @ cur_in.float().T) / cur_out.float().norm().clamp_min(1e-12)).item()
            )
            target_mod.weight.data.add_(delta_l.to(device=target_mod.weight.device, dtype=target_mod.weight.dtype))

            l_next = sorted_layers[idx_l + 1] if idx_l + 1 < len(sorted_layers) else num_layers
            for slice_batches in buffers.slices.values():
                for mb in slice_batches:
                    x = mb["hidden"].to(device)
                    mask = mb["attention_mask"].to(device)
                    x = step_layers(model, x, mask, l_cur, l_next)
                    mb["hidden"] = x.detach().to("cpu")

        # Step 4: 0-extra-pass StopGate at model.model.norm
        norm_mod = core.norm
        w_head = model.lm_head.weight.detach().to(device=device, dtype=torch.float32)

        gate_tokens = buffers.gate_tokens
        hp_fit: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        hm_fit: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        hp_val: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        hm_val: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        sp_val: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        sm_val: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}

        def _top_comp(logits_2d: Tensor, tid: int) -> Tensor:
            masked = logits_2d.clone()
            masked[:, tid] = -1e9
            return masked.max(dim=-1).values.cpu()

        for slice_name, hp_map, hm_map, collect_logits in (
            ("sft_fit", hp_fit, hm_fit, False),
            ("sft_val", hp_val, hm_val, True),
        ):
            for mb in buffers.slices[slice_name]:
                h_norm = norm_mod(mb["hidden"].to(device))
                h_cpu = h_norm.detach().to("cpu", dtype=torch.float32)
                for i, meta in enumerate(mb["metas"]):
                    offset = mb["pad_offsets"][i]
                    for tok in gate_tokens:
                        if tok not in meta.stop_pos_dict:
                            continue
                        tid = buffers.vocab[tok]
                        s_pos = offset + meta.stop_pos_dict[tok]
                        neg_idx = [offset + u for u in _select_negative_indices(meta, tok)]
                        hp_map[tok].append(h_cpu[i, s_pos : s_pos + 1])
                        if neg_idx:
                            hm_map[tok].append(h_cpu[i, neg_idx])
                        if collect_logits:
                            pos_l = h_norm[i, s_pos : s_pos + 1].float() @ w_head.transpose(0, 1)
                            sp_val[tok].append(_top_comp(pos_l, tid))
                            if neg_idx:
                                neg_l = h_norm[i, neg_idx].float() @ w_head.transpose(0, 1)
                                sm_val[tok].append(_top_comp(neg_l, tid))

        for bg_name, hm_map, collect_logits in (
            ("bg_fit", hm_fit, False),
            ("bg_val", hm_val, True),
        ):
            for mb in buffers.slices[bg_name]:
                h_norm = norm_mod(mb["hidden"].to(device))
                h_cpu = h_norm.detach().to("cpu", dtype=torch.float32)
                bmask = mb["attention_mask"]
                for i in range(h_cpu.shape[0]):
                    valid_idx = torch.nonzero(bmask[i] == 1, as_tuple=False).squeeze(-1)
                    if valid_idx.numel() == 0:
                        continue
                    sel = valid_idx[np.linspace(0, valid_idx.numel() - 1, min(12, valid_idx.numel())).astype(int)]
                    h_sel_cpu = h_cpu[i, sel]
                    if collect_logits:
                        l_sel = h_norm[i, sel].float() @ w_head.transpose(0, 1)
                    for tok in gate_tokens:
                        hm_map[tok].append(h_sel_cpu)
                        if collect_logits:
                            sm_val[tok].append(_top_comp(l_sel, buffers.vocab[tok]))

        # Pre-cache PPL evaluation hidden states & base logits at norm
        ppl_chunks_cache: list[tuple[Tensor, Tensor, Tensor]] = []
        base_nll, base_tokens = 0.0, 0
        for mb in buffers.slices["ppl_val"]:
            h_norm = norm_mod(mb["hidden"].to(device))
            iids = mb["input_ids"].to(device)
            bmask = mb["attention_mask"].to(device)
            for i in range(h_norm.shape[0]):
                valid = torch.nonzero(bmask[i] == 1, as_tuple=False).squeeze(-1)
                if valid.numel() < 2:
                    continue
                h_seq = h_norm[i, valid[:-1]].float()
                targets = iids[i, valid[1:]]
                base_logits = h_seq @ w_head.transpose(0, 1)
                base_nll += float(F.cross_entropy(base_logits, targets, reduction="sum").item())
                base_tokens += int(targets.numel())
                ppl_chunks_cache.append((h_seq, targets, base_logits))
        base_ppl = math.exp(base_nll / max(base_tokens, 1))

        delta_lm_post = torch.zeros_like(model.lm_head.weight, device="cpu", dtype=torch.float32)
        gate_post_meta: dict[str, dict[str, float]] = {}

        for tok in gate_tokens:
            if not hp_fit[tok] or not hp_val[tok]:
                continue
            tid = buffers.vocab[tok]
            w0_row = w_head[tid].cpu()
            hp_f = torch.cat(hp_fit[tok], dim=0)
            hm_f = torch.cat(hm_fit[tok], dim=0)
            hp_v = torch.cat(hp_val[tok], dim=0)
            hm_v = torch.cat(hm_val[tok], dim=0)
            sp_v = torch.cat(sp_val[tok], dim=0)
            sm_v = torch.cat(sm_val[tok], dim=0)

            d_dir, surv = protected_fisher_gate_with_survival(hp_f, hm_f, beta=beta, rank=stop_rank)
            d_gpu = d_dir.to(device=device, dtype=torch.float32)
            best = {"alpha": 2.0, "score": -1e9, "tp": 0.0, "fp": 1.0, "ppl_r": 99.0, "survival": surv}

            for alpha in (1.0, 2.0, 4.0, 6.0, 8.0, 12.0):
                w_try = w0_row + alpha * d_dir
                tp = float(((hp_v @ w_try) > sp_v).float().mean().item())
                fp = float(((hm_v @ w_try) > sm_v).float().mean().item())

                nll = 0.0
                for h_seq, targets, base_logits in ppl_chunks_cache:
                    mod_logits = base_logits.clone()
                    mod_logits[:, tid] = mod_logits[:, tid] + alpha * (h_seq @ d_gpu)
                    nll += float(F.cross_entropy(mod_logits, targets, reduction="sum").item())
                ppl_r = math.exp(nll / max(base_tokens, 1)) / max(base_ppl, 1e-12)
                score = tp - 3.0 * fp - (10.0 if ppl_r > 1.03 else 0.0)
                if score > best["score"]:
                    best = {"alpha": alpha, "score": score, "tp": tp, "fp": fp, "ppl_r": ppl_r, "survival": surv}

            delta_lm_post[tid] = best["alpha"] * d_dir
            gate_post_meta[tok] = {k: round(float(v), 4) for k, v in best.items()}
    finally:
        if restore_weights:
            with torch.no_grad():
                for mod_name, backup in orig_backups.items():
                    w_mod = resolve_module(model, mod_name).weight
                    w_mod.data.copy_(backup.to(device=w_mod.device, dtype=w_mod.dtype))

    compile_s = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    return IncrementalCompileResult(
        casc_layers=casc_layers,
        delta_lm_post=delta_lm_post,
        gate_post_meta=gate_post_meta,
        compile_s=compile_s,
        peak_vram_mb=peak_vram_mb,
        drifts=drifts,
    )


@torch.inference_mode()
def legacy_cascade_compile(
    model: torch.nn.Module,
    tokenizer: Any,
    fmt_spec: Mapping[str, Any],
    sft_fit_examples: Sequence[Mapping[str, Any]],
    sft_val_examples: Sequence[Mapping[str, Any]],
    bg_fit_chunks: Sequence[str],
    bg_val_chunks: Sequence[str],
    ppl_val_chunks: Sequence[str],
    target_layers: Sequence[int],
    *,
    target_submodule: str = "self_attn.o_proj",
    mu: float = 120.0,
    beta: float = 0.05,
    rank_cap: int | None = 32,
    stop_rank: int = 128,
    max_c3_examples: int = 64,
    max_c3_tokens: int = 48,
    batch_size: int = 8,
    restore_weights: bool = True,
) -> IncrementalCompileResult:
    """Reference multi-pass Cascade + full-forward StopGate for equivalence and speedup tests."""
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    sorted_layers = sorted(int(l) for l in target_layers)
    c3_fit_examples = list(sft_fit_examples[: min(max_c3_examples, len(sft_fit_examples))])
    y_teach = capture_teacher_targets(
        model,
        tokenizer,
        fmt_spec,
        c3_fit_examples,
        sorted_layers,
        target_submodule=target_submodule,
        batch_size=batch_size,
        max_c3_tokens=max_c3_tokens,
    )
    buffers = build_unified_buffers(
        tokenizer,
        fmt_spec,
        sft_fit_examples,
        sft_val_examples,
        bg_fit_chunks,
        bg_val_chunks,
        ppl_val_chunks,
        batch_size=batch_size,
        max_c3_tokens=max_c3_tokens,
    )

    casc_layers: dict[str, Tensor] = {}
    drifts: dict[str, float] = {}
    c3_count = len(c3_fit_examples)
    orig_backups: dict[str, Tensor] = {}

    try:
        for l_cur in sorted_layers:
            mod_name = f"model.layers.{l_cur}.{target_submodule}"
            target_mod = resolve_module(model, mod_name)
            orig_backups[mod_name] = target_mod.weight.detach().to("cpu", copy=True)
            cap_in: list[Tensor] = []
            cap_out: list[Tensor] = []

            def _hook(_m, inp, res):
                out = res[0] if isinstance(res, tuple) else res
                cap_in.append(inp[0].detach().to("cpu", dtype=torch.float16))
                cap_out.append(out.detach().to("cpu", dtype=torch.float16))

            handle = target_mod.register_forward_hook(_hook)
            sft_in_list: list[Tensor] = []
            sft_out_list: list[Tensor] = []
            bg_in_list: list[Tensor] = []
            seen_c3 = 0
            try:
                for mb in buffers.slices["sft_fit"]:
                    if seen_c3 >= c3_count:
                        break
                    cap_in.clear()
                    cap_out.clear()
                    model(
                        input_ids=mb["input_ids"].to(device),
                        attention_mask=mb["attention_mask"].to(device),
                        use_cache=False,
                    )
                    for i, meta in enumerate(mb["metas"]):
                        if seen_c3 >= c3_count:
                            break
                        offset = mb["pad_offsets"][i]
                        s_pos = max(0, offset + meta.resp_start - 1)
                        e_pos = s_pos + meta.resp_len_c3
                        sft_in_list.append(cap_in[0][i, s_pos:e_pos])
                        sft_out_list.append(cap_out[0][i, s_pos:e_pos])
                        seen_c3 += 1

                for mb in buffers.slices["bg_fit"]:
                    cap_in.clear()
                    cap_out.clear()
                    model(
                        input_ids=mb["input_ids"].to(device),
                        attention_mask=mb["attention_mask"].to(device),
                        use_cache=False,
                    )
                    bx = cap_in[0]
                    bmask = mb["attention_mask"]
                    for i in range(bx.shape[0]):
                        valid = bx[i, bmask[i] == 1]
                        if valid.shape[0] > 0:
                            sel = np.linspace(0, valid.shape[0] - 1, min(48, valid.shape[0])).astype(int)
                            bg_in_list.append(valid[sel])
            finally:
                handle.remove()

            cur_in = torch.cat(sft_in_list, dim=0)
            cur_out = torch.cat(sft_out_list, dim=0)
            cur_bg = torch.cat(bg_in_list, dim=0)
            delta_l = protected_ridge_delta(
                cur_in,
                cur_bg,
                y_teach[l_cur],
                cur_out,
                mu=mu,
                beta=beta,
                rank_cap=rank_cap,
                solve_device=device,
            )
            casc_layers[mod_name] = delta_l
            drifts[mod_name] = float(
                (torch.linalg.norm(delta_l.float() @ cur_in.float().T) / cur_out.float().norm().clamp_min(1e-12)).item()
            )
            target_mod.weight.data.add_(delta_l.to(device=target_mod.weight.device, dtype=target_mod.weight.dtype))

        # Separate full-forward StopGate capture (legacy)
        lm_cap: list[Tensor] = []
        lm_handle = model.lm_head.register_forward_pre_hook(lambda _m, inp: lm_cap.append(inp[0].detach().to("cpu", dtype=torch.float32)))
        gate_tokens = buffers.gate_tokens
        hp_fit: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        hm_fit: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        hp_val: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        hm_val: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        sp_val: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}
        sm_val: dict[str, list[Tensor]] = {t: [] for t in gate_tokens}

        def _top_comp(logits_2d: Tensor, tid: int) -> Tensor:
            masked = logits_2d.float().clone()
            masked[:, tid] = -1e9
            return masked.max(dim=-1).values.cpu()

        try:
            for slice_name, hp_map, hm_map, collect_logits in (
                ("sft_fit", hp_fit, hm_fit, False),
                ("sft_val", hp_val, hm_val, True),
            ):
                for mb in buffers.slices[slice_name]:
                    lm_cap.clear()
                    logits = model(
                        input_ids=mb["input_ids"].to(device),
                        attention_mask=mb["attention_mask"].to(device),
                        use_cache=False,
                    ).logits
                    h_cpu = lm_cap[0]
                    for i, meta in enumerate(mb["metas"]):
                        offset = mb["pad_offsets"][i]
                        for tok in gate_tokens:
                            if tok not in meta.stop_pos_dict:
                                continue
                            tid = buffers.vocab[tok]
                            s_pos = offset + meta.stop_pos_dict[tok]
                            neg_idx = [offset + u for u in _select_negative_indices(meta, tok)]
                            hp_map[tok].append(h_cpu[i, s_pos : s_pos + 1])
                            if neg_idx:
                                hm_map[tok].append(h_cpu[i, neg_idx])
                            if collect_logits:
                                sp_val[tok].append(_top_comp(logits[i, s_pos : s_pos + 1], tid))
                                if neg_idx:
                                    sm_val[tok].append(_top_comp(logits[i, neg_idx], tid))

            for bg_name, hm_map, collect_logits in (
                ("bg_fit", hm_fit, False),
                ("bg_val", hm_val, True),
            ):
                for mb in buffers.slices[bg_name]:
                    lm_cap.clear()
                    logits = model(
                        input_ids=mb["input_ids"].to(device),
                        attention_mask=mb["attention_mask"].to(device),
                        use_cache=False,
                    ).logits
                    h_cpu = lm_cap[0]
                    bmask = mb["attention_mask"]
                    for i in range(h_cpu.shape[0]):
                        valid_idx = torch.nonzero(bmask[i] == 1, as_tuple=False).squeeze(-1)
                        if valid_idx.numel() == 0:
                            continue
                        sel = valid_idx[np.linspace(0, valid_idx.numel() - 1, min(12, valid_idx.numel())).astype(int)]
                        for tok in gate_tokens:
                            hm_map[tok].append(h_cpu[i, sel])
                            if collect_logits:
                                sm_val[tok].append(_top_comp(logits[i, sel], buffers.vocab[tok]))
        finally:
            lm_handle.remove()

        def _full_ppl_eval() -> float:
            nll, ntok = 0.0, 0
            for mb in buffers.slices["ppl_val"]:
                iids = mb["input_ids"].to(device)
                bmask = mb["attention_mask"].to(device)
                logits = model(input_ids=iids, attention_mask=bmask, use_cache=False).logits
                for i in range(iids.shape[0]):
                    valid = torch.nonzero(bmask[i] == 1, as_tuple=False).squeeze(-1)
                    if valid.numel() < 2:
                        continue
                    l_seq = logits[i, valid[:-1]].float()
                    targets = iids[i, valid[1:]]
                    nll += float(F.cross_entropy(l_seq, targets, reduction="sum").item())
                    ntok += int(targets.numel())
            return math.exp(nll / max(ntok, 1))

        base_ppl = _full_ppl_eval()
        delta_lm_post = torch.zeros_like(model.lm_head.weight, device="cpu", dtype=torch.float32)
        gate_post_meta: dict[str, dict[str, float]] = {}

        for tok in gate_tokens:
            if not hp_fit[tok] or not hp_val[tok]:
                continue
            tid = buffers.vocab[tok]
            w0_row = model.lm_head.weight.detach()[tid].to("cpu", dtype=torch.float32)
            hp_f = torch.cat(hp_fit[tok], dim=0)
            hm_f = torch.cat(hm_fit[tok], dim=0)
            hp_v = torch.cat(hp_val[tok], dim=0)
            hm_v = torch.cat(hm_val[tok], dim=0)
            sp_v = torch.cat(sp_val[tok], dim=0)
            sm_v = torch.cat(sm_val[tok], dim=0)
            d_dir, surv = protected_fisher_gate_with_survival(hp_f, hm_f, beta=beta, rank=stop_rank)
            best = {"alpha": 2.0, "score": -1e9, "tp": 0.0, "fp": 1.0, "ppl_r": 99.0, "survival": surv}
            for alpha in (1.0, 2.0, 4.0, 6.0, 8.0, 12.0):
                w_try = w0_row + alpha * d_dir
                tp = float(((hp_v @ w_try) > sp_v).float().mean().item())
                fp = float(((hm_v @ w_try) > sm_v).float().mean().item())
                cand_lm = delta_lm_post.clone()
                cand_lm[tid] = alpha * d_dir
                with in_place_patch_dict(model, {"lm_head": cand_lm}):
                    ppl_r = _full_ppl_eval() / max(base_ppl, 1e-12)
                score = tp - 3.0 * fp - (10.0 if ppl_r > 1.03 else 0.0)
                if score > best["score"]:
                    best = {"alpha": alpha, "score": score, "tp": tp, "fp": fp, "ppl_r": ppl_r, "survival": surv}
            delta_lm_post[tid] = best["alpha"] * d_dir
            gate_post_meta[tok] = {k: round(float(v), 4) for k, v in best.items()}
    finally:
        if restore_weights:
            with torch.no_grad():
                for mod_name, backup in orig_backups.items():
                    w_mod = resolve_module(model, mod_name).weight
                    w_mod.data.copy_(backup.to(device=w_mod.device, dtype=w_mod.dtype))

    compile_s = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
    )
    return IncrementalCompileResult(
        casc_layers=casc_layers,
        delta_lm_post=delta_lm_post,
        gate_post_meta=gate_post_meta,
        compile_s=compile_s,
        peak_vram_mb=peak_vram_mb,
        drifts=drifts,
    )
