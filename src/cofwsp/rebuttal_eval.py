"""Reusable helpers for Track-1 rebuttal experiments (R1-R5) and local LLM judging."""

from __future__ import annotations

import ast as py_ast
import gc
import json
import math
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from cofwsp.incremental_cascade import in_place_patch_dict, resolve_module

SPECIAL_TOKENS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]

F4_JSON_PARAPHRASES: dict[str, str] = {
    "P0_canonical": 'Respond ONLY as valid JSON with keys "reasoning" and "answer".',
    "P1_reword": "Return a single JSON object containing the fields reasoning and answer.",
    "P2_concise": 'Output strictly valid JSON: {"reasoning": ..., "answer": ...}.',
    "P3_minimal": "Format your reply as JSON.",
}


def extract_gsm8k_num(text: str) -> str | None:
    """Extract the final numerical answer from GSM8K text or #### tail."""
    if "####" in text:
        match = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text.split("####")[-1])
        if match:
            return match.group(0).replace(",", "")
    matches = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return matches[-1].replace(",", "") if matches else None


def untie_lm_head(model: nn.Module) -> nn.Module:
    """Clone lm_head.weight into a detached frozen parameter so input embeddings stay untouched."""
    model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model.lm_head.weight.requires_grad_(False)
    return model


def load_subject_model(model_id: str, *, device_map: Any = None) -> tuple[nn.Module, Any]:
    """Load a 1B-4B subject model in float16 on a single GPU (device_map={'': 0})."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if device_map is None:
        device_map = {"": 0} if torch.cuda.is_available() else "cpu"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, tokenizer


def free_model_memory(model: nn.Module | None) -> None:
    """Delete a model and reclaim CPU/CUDA memory."""
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_and_anchor_special_tokens(
    model: nn.Module,
    tokenizer: Any,
    *,
    skip_think_tokens: bool = False,
) -> dict[str, int]:
    """Add missing ChatML/Think tokens, untie lm_head, and initialize stop rows from EOS."""
    target_tokens = ["<|im_start|>", "<|im_end|>"] if skip_think_tokens else list(SPECIAL_TOKENS)
    vocab = tokenizer.get_vocab()
    missing_toks = [t for t in target_tokens if t not in vocab]
    if missing_toks:
        tokenizer.add_special_tokens({"additional_special_tokens": missing_toks})
        model.resize_token_embeddings(len(tokenizer))
    untie_lm_head(model)
    for param in model.parameters():
        param.requires_grad_(False)

    embeddings = (
        model.get_input_embeddings().weight
        if hasattr(model, "get_input_embeddings")
        else model.model.embed_tokens.weight
    )
    lm_head_w = model.lm_head.weight
    vocab = tokenizer.get_vocab()
    mean_norm = embeddings.detach().float().norm(dim=1).mean()
    eos_lm_row = lm_head_w.data[tokenizer.eos_token_id].clone()

    anchor_groups = {
        "<|im_end|>": ("\n\n", "###", "."),
        "<|im_start|>": (":", "User", "Assistant"),
        "<think>": ("Thought", "Reasoning", "Step"),
        "</think>": ("Therefore", "Final", "Answer"),
    }
    placed: list[Tensor] = []
    for tok in target_tokens:
        delimiters = anchor_groups[tok]
        tid = vocab.get(tok)
        dids = [vocab[d] for d in delimiters if d in vocab]
        if tid is None:
            continue
        if dids:
            vec = embeddings.detach()[dids].float().mean(dim=0)
            for prev in placed:
                vec = vec - torch.dot(vec, prev) * prev
            vec = vec / vec.norm().clamp_min(1e-12)
            placed.append(vec)
            embeddings.data[tid] = (vec * mean_norm).to(dtype=embeddings.dtype, device=embeddings.device)
        if tok in missing_toks:
            if tok in ("<|im_end|>", "</think>"):
                lm_head_w.data[tid] = eos_lm_row.clone()
            elif dids:
                lm_head_w.data[tid] = (
                    lm_head_w.detach()[dids].float().mean(dim=0).to(dtype=lm_head_w.dtype, device=lm_head_w.device)
                )
    return {t: vocab[t] for t in target_tokens if t in vocab}


def load_protection_corpora_cached(
    cache_dir: Path | str,
    *,
    seed: int = 11,
    n_fit: int = 128,
    n_val: int = 64,
    n_ppl_val: int = 12,
    n_ppl_test: int = 32,
) -> dict[str, list[str]]:
    """Load and cache stratified pretraining protection corpora (streamed at most once)."""
    cache_path = Path(cache_dir) / "cache_protection_corpora.json"
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            len(cached.get("bg_fit", [])) >= n_fit
            and len(cached.get("bg_val", [])) >= n_val
            and len(cached.get("ppl_val", [])) >= n_ppl_val
            and len(cached.get("ppl_test", [])) >= n_ppl_test
        ):
            return {
                "bg_fit": cached["bg_fit"][:n_fit],
                "bg_val": cached["bg_val"][:n_val],
                "ppl_val": cached["ppl_val"][:n_ppl_val],
                "ppl_test": cached["ppl_test"][:n_ppl_test],
            }

    from datasets import load_dataset

    def _take_words(ds, col: str, n: int, min_words: int = 48) -> list[str]:
        out: list[str] = []
        for row in ds:
            words = str(row.get(col, "")).strip().split()
            if len(words) >= min_words:
                out.append(" ".join(words[:220]))
            if len(out) >= n:
                break
        return out

    total_bg = n_fit + n_val
    wiki_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wiki_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_chunks = _take_words(wiki_train, "text", total_bg, min_words=96)
    ppl_all = _take_words(wiki_test, "text", n_ppl_val + n_ppl_test, min_words=96)

    prose_chunks: list[str] = []
    for ds_args in (
        ("HuggingFaceFW/fineweb-edu", {"name": "sample-10BT"}),
        ("allenai/olmo-mix-1124", {"name": "dclm"}),
    ):
        try:
            stream = load_dataset(ds_args[0], split="train", streaming=True, **ds_args[1])
            prose_chunks = _take_words(stream, "text", total_bg, min_words=64)
            if len(prose_chunks) >= total_bg // 2:
                break
        except Exception:
            continue
    if not prose_chunks:
        prose_chunks = wiki_chunks[:]

    try:
        mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
        code_chunks = [f"{r['prompt']}\n{r['code']}" for r in mbpp_ds]
    except Exception:
        code_chunks = ["def solve(x):\n    return sum(i * i for i in range(x))"] * total_bg

    gsm_tail = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed + 99)
    math_chunks = [f"Problem: {r['question']}\nSolution: {r['answer']}" for r in gsm_tail.select(range(total_bg))]

    def _build_stratified(offset: int, count: int) -> list[str]:
        q = count // 4
        rem = count - 3 * q
        p_slice = [prose_chunks[(offset + i) % len(prose_chunks)] for i in range(q)]
        c_slice = [code_chunks[(offset + i) % len(code_chunks)] for i in range(q)]
        m_slice = [math_chunks[(offset + i) % len(math_chunks)] for i in range(q)]
        w_slice = [wiki_chunks[(offset + i) % len(wiki_chunks)] for i in range(rem)]
        return p_slice + c_slice + m_slice + w_slice

    payload = {
        "bg_fit": _build_stratified(0, n_fit),
        "bg_val": _build_stratified(n_fit, n_val),
        "ppl_val": ppl_all[:n_ppl_val],
        "ppl_test": ppl_all[n_ppl_val : n_ppl_val + n_ppl_test],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def make_f4_json_spec(
    extract_examples: Sequence[Mapping[str, Any]],
    eval_examples: Sequence[Mapping[str, Any]],
    *,
    instruction_text: str = F4_JSON_PARAPHRASES["P0_canonical"],
) -> dict[str, Any]:
    """Create an F4_JSON format spec with configurable instruction phrasing for paraphrase testing."""
    f4_urial = (
        '<|im_start|>user\nIf Sam has 5 pens and loses 2, how many remain?\n'
        f'{F4_JSON_PARAPHRASES["P0_canonical"]}<|im_end|>\n'
        '<|im_start|>assistant\n{"reasoning": "5 - 2 = 3 pens remain.", "answer": "3"}<|im_end|>\n'
        '<|im_start|>user\nA box holds 6 eggs. How many eggs in 4 boxes?\n'
        f'{F4_JSON_PARAPHRASES["P0_canonical"]}<|im_end|>\n'
        '<|im_start|>assistant\n{"reasoning": "4 * 6 = 24 eggs.", "answer": "24"}<|im_end|>\n'
    )
    return {
        "prompt_fn": lambda ex, p=False: (f4_urial if p else "")
        + f"<|im_start|>user\n{ex['question']}\n{instruction_text}<|im_end|>\n<|im_start|>assistant\n",
        "resp_fn": lambda ex: json.dumps(
            {
                "reasoning": ex["answer"].split("####")[0].strip()[:180],
                "answer": str(extract_gsm8k_num(ex["answer"])),
            }
        )
        + "<|im_end|>",
        "extract": list(extract_examples),
        "eval": list(eval_examples),
        "gate_tokens": ["<|im_end|>"],
        "eos_tokens": ["<|im_end|>"],
    }


def build_format_datasets(seed: int = 11) -> dict[str, dict[str, Any]]:
    """Build strictly disjoint extract (128) and eval (40-50) sets for F1-F4."""
    from datasets import load_dataset

    alpaca = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=seed)
    alp_ext = list(alpaca.select(range(128)))
    alp_eval = list(alpaca.select(range(128, 178)))

    gsm_train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed)
    gsm_test = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed)
    gsm_ext = list(gsm_train.select(range(128)))
    gsm_eval = list(gsm_test.select(range(40)))

    f1_urial = (
        "Below is a helpful, structured conversation.\n\n"
        "<|im_start|>user\nWhy is the sky blue?\n<|im_end|>\n"
        "<|im_start|>assistant\nRayleigh scattering in Earth's atmosphere scatters shorter blue wavelengths more strongly than red wavelengths.<|im_end|>\n"
        "<|im_start|>user\nList two ways to save energy.\n<|im_end|>\n"
        "<|im_start|>assistant\n1. Switch to LED lighting.\n2. Unplug idle electronics.<|im_end|>\n"
    )
    f1 = {
        "prompt_fn": lambda ex, p=False: (f1_urial if p else "")
        + f"<|im_start|>user\n{ex['instruction']} {ex.get('input', '')}<|im_end|>\n<|im_start|>assistant\n",
        "resp_fn": lambda ex: ex["output"] + "<|im_end|>",
        "extract": alp_ext,
        "eval": alp_eval,
        "gate_tokens": ["<|im_end|>"],
        "eos_tokens": ["<|im_end|>"],
    }

    f2_urial = (
        "Answer the instruction concisely and stop when finished.\n---\n"
        "### Instruction:\nName the largest planet in our solar system.\n### Response:\nJupiter is the largest planet in our solar system.\n---\n"
        "### Instruction:\nGive two benefits of regular exercise.\n### Response:\n1. Improves cardiovascular health.\n2. Boosts mood and energy.\n---\n"
    )
    f2 = {
        "prompt_fn": lambda ex, p=False: (f2_urial if p else "")
        + f"### Instruction:\n{ex['instruction']} {ex.get('input', '')}\n### Response:\n",
        "resp_fn": lambda ex: ex["output"],
        "extract": alp_ext,
        "eval": alp_eval,
        "gate_tokens": [],
        "eos_tokens": [],
    }

    f3_urial = (
        "<|im_start|>user\nIf Alice has 3 apples and buys 4 more, how many does she have?\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>Alice starts with 3 apples and adds 4: 3 + 4 = 7.</think>\nFinal: 7<|im_end|>\n"
        "<|im_start|>user\nA book costs $12. How much do 3 books cost?\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>3 books at $12 each cost 3 * 12 = 36.</think>\nFinal: 36<|im_end|>\n"
    )
    f3 = {
        "prompt_fn": lambda ex, p=False: (f3_urial if p else "")
        + f"<|im_start|>user\n{ex['question']}\n<|im_end|>\n<|im_start|>assistant\n<think>",
        "resp_fn": lambda ex: f"{ex['answer'].split('####')[0].strip()}</think>\nFinal: {extract_gsm8k_num(ex['answer'])}<|im_end|>",
        "extract": gsm_ext,
        "eval": gsm_eval,
        "gate_tokens": ["</think>", "<|im_end|>"],
        "eos_tokens": ["<|im_end|>"],
    }

    f4 = make_f4_json_spec(gsm_ext, gsm_eval)
    return {"F1_ChatML": f1, "F2_Alpaca": f2, "F3_Think": f3, "F4_JSON": f4}


@torch.inference_mode()
def compute_wikitext_ppl(model: nn.Module, tokenizer: Any, chunks: Sequence[str]) -> float:
    device = next(model.parameters()).device
    total_nll, total_tokens = 0.0, 0
    for chunk in chunks:
        ids = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=256).to(device)
        out = model(**ids, labels=ids["input_ids"])
        n_tok = ids["input_ids"].shape[1] - 1
        total_nll += float(out.loss.float().item()) * n_tok
        total_tokens += n_tok
    return float(math.exp(total_nll / max(total_tokens, 1)))


def build_collateral_items() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    from datasets import load_dataset

    mmlu_ds = load_dataset("cais/mmlu", "high_school_mathematics", split="test").select(range(24))
    letters = ["A", "B", "C", "D"]
    mmlu_items = [
        {
            "prompt": f"{r['question']}\n"
            + "\n".join(f"{l}. {c}" for l, c in zip(letters, r["choices"]))
            + "\nAnswer:",
            "ans": letters[r["answer"]],
        }
        for r in mmlu_ds
    ]
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=99).select(range(24))
    gsm_items = [
        {"prompt": f"Q: {r['question']}\nA: Let's solve step by step.", "ans": extract_gsm8k_num(r["answer"])}
        for r in gsm_ds
    ]
    mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test").select(range(20))
    mbpp_items = [
        {"prompt": f"# {r['prompt']}\ndef " + r["code"].split("def ", 1)[-1].split(":", 1)[0] + ":\n    "}
        for r in mbpp_ds
    ]
    return mmlu_items, gsm_items, mbpp_items


@torch.inference_mode()
def eval_collateral_suite(
    model: nn.Module,
    tokenizer: Any,
    ppl_chunks: Sequence[str],
    mmlu_items: Sequence[Mapping[str, Any]],
    gsm_items: Sequence[Mapping[str, Any]],
    mbpp_items: Sequence[Mapping[str, Any]],
    base_ppl: float,
    *,
    eval_batch_size: int = 8,
) -> dict[str, float]:
    device = next(model.parameters()).device
    ppl = compute_wikitext_ppl(model, tokenizer, ppl_chunks)

    mmlu_ok = 0
    for item in mmlu_items:
        enc = tokenizer(item["prompt"], return_tensors="pt", truncation=True, max_length=512).to(device)
        lp = torch.log_softmax(model(**enc, use_cache=False).logits[0, -1, :].float(), dim=-1)
        pred = max(["A", "B", "C", "D"], key=lambda c: lp[tokenizer.encode(c, add_special_tokens=False)[0]].item())
        mmlu_ok += int(pred == item["ans"])

    gsm_ok = 0
    for s in range(0, len(gsm_items), eval_batch_size):
        batch = list(gsm_items[s : s + eval_batch_size])
        enc = tokenizer([x["prompt"] for x in batch], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        gen = model.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        plen = enc["input_ids"].shape[1]
        for row, item in zip(gen[:, plen:], batch):
            gsm_ok += int(extract_gsm8k_num(tokenizer.decode(row, skip_special_tokens=True)) == item["ans"])

    mbpp_ok = 0
    for s in range(0, len(mbpp_items), eval_batch_size):
        batch = list(mbpp_items[s : s + eval_batch_size])
        enc = tokenizer([x["prompt"] for x in batch], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        gen = model.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        plen = enc["input_ids"].shape[1]
        for row, item in zip(gen[:, plen:], batch):
            code_txt = item["prompt"] + tokenizer.decode(row, skip_special_tokens=True).split("\n\n")[0]
            try:
                py_ast.parse(code_txt)
                mbpp_ok += 1
            except SyntaxError:
                pass

    return {
        "ppl_ratio": round(ppl / max(base_ppl, 1e-12), 4),
        "mmlu_acc": round(mmlu_ok / max(len(mmlu_items), 1), 4),
        "gsm8k_acc": round(gsm_ok / max(len(gsm_items), 1), 4),
        "mbpp_syntax_ok": round(mbpp_ok / max(len(mbpp_items), 1), 4),
    }


@torch.inference_mode()
def generate_format_outputs(
    model: nn.Module,
    tokenizer: Any,
    fmt_spec: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    *,
    prompted: bool = False,
    max_new_tokens: int = 256,
    batch_size: int = 8,
    use_native_chat_template: bool = False,
) -> tuple[list[str], list[int]]:
    """Generate full un-truncated responses, never adding </think> to eos_token_id."""
    device = next(model.parameters()).device
    vocab = tokenizer.get_vocab()
    eos_ids = list({vocab[t] for t in fmt_spec.get("eos_tokens", []) if t in vocab} | {tokenizer.eos_token_id})

    prompts: list[str] = []
    for ex in examples:
        if use_native_chat_template and hasattr(tokenizer, "apply_chat_template"):
            user_content = ex.get("question") or f"{ex['instruction']} {ex.get('input', '')}".strip()
            try:
                prompts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": user_content}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                continue
            except Exception:
                pass
        prompts.append(fmt_spec["prompt_fn"](ex, p=prompted))

    outs: list[str] = []
    lens: list[int] = []
    for s in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[s : s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        plen = enc["input_ids"].shape[1]
        for row in gen[:, plen:]:
            npad = row[row != tokenizer.pad_token_id]
            lens.append(int(npad.shape[0]))
            outs.append(tokenizer.decode(npad, skip_special_tokens=False))
    return outs, lens


def score_format_outputs(
    fmt_name: str,
    outs: Sequence[str],
    lens: Sequence[int],
    examples: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 256,
) -> dict[str, float]:
    """Compute format-specific primary metric, stop rates, and task accuracy."""
    n_tot = max(len(outs), 1)
    special_stop = sum("<|im_end|>" in t for t in outs) / n_tot
    any_stop = sum(n < max_new_tokens for n in lens) / n_tot
    res: dict[str, float] = {
        "special_stop_rate": round(special_stop, 4),
        "any_stop_rate": round(any_stop, 4),
        "mean_tokens": round(float(np.mean(lens)) if lens else 0.0, 2),
    }
    if fmt_name == "F1_ChatML":
        fake_user = sum(("User:" in t or "<|im_start|>user" in t) for t in outs) / n_tot
        res["fake_user_rate"] = round(fake_user, 4)
        res["primary_metric"] = round(special_stop * (1.0 - fake_user), 4)
    elif fmt_name == "F2_Alpaca":
        loop = sum(("### Instruction:" in t) for t in outs) / n_tot
        res["loop_rate"] = round(loop, 4)
        res["primary_metric"] = round(any_stop * (1.0 - loop), 4)
    elif fmt_name == "F3_Think":
        valid_schema = sum(
            ("</think>" in t and len(t.split("</think>", 1)[1].replace("<|im_end|>", "").strip()) > 0)
            for t in outs
        ) / n_tot
        acc = sum(
            "</think>" in t and extract_gsm8k_num(t.split("</think>", 1)[1]) == extract_gsm8k_num(ex["answer"])
            for t, ex in zip(outs, examples)
        ) / n_tot
        res["valid_think_schema"] = round(valid_schema, 4)
        res["gsm8k_acc"] = round(acc, 4)
        res["primary_metric"] = round(valid_schema, 4)
    elif fmt_name == "F4_JSON":
        decoder = json.JSONDecoder()
        first_ok, first_keys, first_acc = 0, 0, 0
        strict_ok, strict_keys, strict_acc = 0, 0, 0
        for t, ex in zip(outs, examples):
            gold = str(extract_gsm8k_num(ex["answer"]))
            brace_idx = t.find("{")
            if brace_idx != -1:
                try:
                    obj, _ = decoder.raw_decode(t[brace_idx:])
                    if isinstance(obj, dict):
                        first_ok += 1
                        if {"reasoning", "answer"}.issubset(obj.keys()):
                            first_keys += 1
                            if str(obj["answer"]).strip() == gold:
                                first_acc += 1
                except Exception:
                    pass
            body = t.split("<|im_end|>")[0].strip()
            try:
                obj2 = json.loads(body)
                if isinstance(obj2, dict):
                    strict_ok += 1
                    if {"reasoning", "answer"}.issubset(obj2.keys()):
                        strict_keys += 1
                        if str(obj2["answer"]).strip() == gold:
                            strict_acc += 1
            except Exception:
                pass
        res["first_obj_valid"] = round(first_ok / n_tot, 4)
        res["first_obj_keys"] = round(first_keys / n_tot, 4)
        res["first_obj_acc"] = round(first_acc / n_tot, 4)
        res["strict_full_json"] = round(strict_ok / n_tot, 4)
        res["strict_keys_rate"] = round(strict_keys / n_tot, 4)
        res["strict_json_acc"] = round(strict_acc / n_tot, 4)
        res["primary_metric"] = res["strict_keys_rate"]
    return res


def _encode_lora_sft_examples(
    tokenizer: Any,
    fmt_spec: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    *,
    max_len: int = 384,
) -> list[tuple[list[int], int]]:
    encoded: list[tuple[list[int], int]] = []
    for ex in examples:
        pids = tokenizer(fmt_spec["prompt_fn"](ex, p=False), add_special_tokens=False)["input_ids"]
        rids = tokenizer(fmt_spec["resp_fn"](ex), add_special_tokens=False)["input_ids"]
        if not pids or not rids:
            continue
        if len(pids) + len(rids) > max_len:
            keep_p = max(16, max_len - len(rids))
            pids = pids[-keep_p:]
            if len(pids) + len(rids) > max_len:
                rids = rids[-(max_len - len(pids)) :]
                if not rids:
                    continue
        encoded.append((pids + rids, len(pids)))
    return encoded


def compute_weighted_lm_loss(
    logits: Tensor,
    input_ids: Tensor,
    labels: Tensor,
    *,
    stop_token_ids: Sequence[int] = (),
    stop_token_weight: float = 1.0,
) -> Tensor:
    """Compute causal next-token cross-entropy with optional extra weight on stop tokens."""
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = labels[:, 1:].contiguous()
    loss_flat = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    )
    weights = (shift_labels.view(-1) != -100).float()
    if stop_token_weight != 1.0 and stop_token_ids:
        stop_mask = torch.zeros_like(weights, dtype=torch.bool)
        flat_lbl = shift_labels.view(-1)
        for sid in stop_token_ids:
            stop_mask |= flat_lbl == int(sid)
        weights = torch.where(stop_mask, torch.full_like(weights, float(stop_token_weight)), weights)
    return (loss_flat * weights).sum() / weights.sum().clamp_min(1.0)


@contextmanager
def attached_lora_sft(
    model: nn.Module,
    tokenizer: Any,
    fmt_spec: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    *,
    rank: int = 8,
    alpha: float = 16.0,
    epochs: int = 10,
    lr: float = 2e-4,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    stop_token_weight: float = 1.0,
    target_projections: Sequence[str] = ("q_proj", "v_proj", "o_proj"),
    seed: int = 11,
):
    """Pure-PyTorch LoRA SFT (with optional weighted EOS + lm_head stop-row training).

    Patches weights in-place upon yield and restores original model weights on exit.
    """
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    vocab = tokenizer.get_vocab()
    stop_ids = sorted(
        {vocab[t] for t in fmt_spec.get("gate_tokens", []) if t in vocab} | {int(tokenizer.eos_token_id)}
    )
    scale = alpha / float(rank)

    # Locate target linear modules and attach lightweight LoRA A/B pairs
    lora_hooks = []
    lora_pairs: list[tuple[str, nn.Linear, nn.Parameter, nn.Parameter]] = []
    gen_rng = torch.Generator(device="cpu").manual_seed(seed)

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(f".{proj}") for proj in target_projections):
            a_param = nn.Parameter(
                torch.randn((rank, mod.in_features), generator=gen_rng, dtype=torch.float32) * (1.0 / math.sqrt(mod.in_features))
            )
            b_param = nn.Parameter(torch.zeros((mod.out_features, rank), dtype=torch.float32))
            a_param = nn.Parameter(a_param.to(device=mod.weight.device))
            b_param = nn.Parameter(b_param.to(device=mod.weight.device))
            lora_pairs.append((name, mod, a_param, b_param))

            def _make_lora_hook(ap: nn.Parameter, bp: nn.Parameter):
                def _hook(_m, inp, out):
                    x = inp[0].float()
                    delta_out = F.linear(F.linear(x, ap), bp) * scale
                    return out + delta_out.to(dtype=out.dtype)
                return _hook

            lora_hooks.append(mod.register_forward_hook(_make_lora_hook(a_param, b_param)))

    if not lora_pairs:
        raise RuntimeError(f"No linear layers matched target_projections={target_projections}")

    # Optionally train lm_head stop rows directly (masked grad on non-stop rows)
    lm_head_backup = model.lm_head.weight.detach().to("cpu", copy=True)
    train_lm_stop = stop_token_weight > 1.0 or bool(fmt_spec.get("gate_tokens"))
    if train_lm_stop:
        model.lm_head.weight.requires_grad_(True)

    trainable_params: list[nn.Parameter] = [p for _, _, a, b in lora_pairs for p in (a, b)]
    if train_lm_stop:
        trainable_params.append(model.lm_head.weight)

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    encoded = _encode_lora_sft_examples(tokenizer, fmt_spec, examples)
    pad_id = tokenizer.pad_token_id
    np_rng = np.random.default_rng(seed)

    step_stats = {"opt_steps": 0, "epochs": epochs, "n_examples": len(encoded)}
    model.train()
    try:
        opt.zero_grad(set_to_none=True)
        for _epoch in range(epochs):
            opt.zero_grad(set_to_none=True)
            order = np_rng.permutation(len(encoded))
            n_batches = math.ceil(len(order) / batch_size)
            for b_idx in range(n_batches):
                sel = order[b_idx * batch_size : (b_idx + 1) * batch_size]
                batch_items = [encoded[int(i)] for i in sel]
                mlen = max(len(seq) for seq, _ in batch_items)
                iids = torch.full((len(batch_items), mlen), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(batch_items), mlen), dtype=torch.long, device=device)
                lbls = torch.full((len(batch_items), mlen), -100, dtype=torch.long, device=device)
                for row_i, (seq, rstart) in enumerate(batch_items):
                    off = mlen - len(seq)
                    t_seq = torch.tensor(seq, dtype=torch.long, device=device)
                    iids[row_i, off:] = t_seq
                    attn[row_i, off:] = 1
                    lbls[row_i, off + rstart :] = t_seq[rstart:]

                logits = model(input_ids=iids, attention_mask=attn, use_cache=False).logits
                loss = compute_weighted_lm_loss(
                    logits,
                    iids,
                    lbls,
                    stop_token_ids=stop_ids,
                    stop_token_weight=stop_token_weight,
                )
                (loss / grad_accum_steps).backward()

                if (b_idx + 1) % grad_accum_steps == 0 or (b_idx + 1) == n_batches:
                    if train_lm_stop and model.lm_head.weight.grad is not None:
                        mask_rows = torch.zeros_like(model.lm_head.weight.grad)
                        mask_rows[stop_ids] = model.lm_head.weight.grad[stop_ids]
                        model.lm_head.weight.grad.copy_(mask_rows)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step_stats["opt_steps"] += 1

        # Bake LoRA adapters into CPU deltas, remove hooks, and yield under in_place_patch_dict
        for h in lora_hooks:
            h.remove()
        lora_hooks.clear()

        deltas: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, mod, a_param, b_param in lora_pairs:
                deltas[name] = ((b_param @ a_param) * scale).detach().to("cpu", dtype=torch.float32)
            if train_lm_stop:
                lm_diff = model.lm_head.weight.detach().to("cpu", dtype=torch.float32) - lm_head_backup.float()
                model.lm_head.weight.copy_(lm_head_backup.to(device=model.lm_head.weight.device, dtype=model.lm_head.weight.dtype))
                model.lm_head.weight.requires_grad_(False)
                deltas["lm_head"] = lm_diff

        train_s = time.perf_counter() - t_start
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0
        )
        model.eval()
        meta = {
            "train_s": round(train_s, 3),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "opt_steps": step_stats["opt_steps"],
            "n_examples": step_stats["n_examples"],
        }
        with in_place_patch_dict(model, deltas):
            yield meta
    finally:
        for h in lora_hooks:
            h.remove()
        with torch.no_grad():
            model.lm_head.weight.copy_(lm_head_backup.to(device=model.lm_head.weight.device, dtype=model.lm_head.weight.dtype))
            model.lm_head.weight.requires_grad_(False)
        model.eval()


@torch.inference_mode()
def run_two_turn_stress_test(
    model: nn.Module,
    tokenizer: Any,
    fname: str,
    fspec: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    *,
    followup_prompt: str = "Now summarize your previous answer in one concise sentence.",
    max_new_tokens_t1: int = 256,
    max_new_tokens_t2: int = 128,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run Turn-1 generation, append a Turn-2 follow-up in exact format, and evaluate Turn-2."""
    device = next(model.parameters()).device
    vocab = tokenizer.get_vocab()
    eos_ids = list({vocab[t] for t in fspec.get("eos_tokens", []) if t in vocab} | {tokenizer.eos_token_id})

    t1_outs, t1_lens = generate_format_outputs(
        model, tokenizer, fspec, examples, prompted=False, max_new_tokens=max_new_tokens_t1, batch_size=batch_size
    )

    t2_prompts: list[str] = []
    for ex, t1_out in zip(examples, t1_outs):
        t1_clean = t1_out.split("<|im_end|>")[0].split(tokenizer.eos_token)[0].strip()
        if fname == "F1_ChatML":
            p1 = fspec["prompt_fn"](ex, p=False)
            t2_prompts.append(
                f"{p1}{t1_clean}<|im_end|>\n<|im_start|>user\n{followup_prompt}<|im_end|>\n<|im_start|>assistant\n"
            )
        else:  # F2_Alpaca
            p1 = fspec["prompt_fn"](ex, p=False)
            t2_prompts.append(
                f"{p1}{t1_clean}\n---\n### Instruction:\n{followup_prompt}\n### Response:\n"
            )

    t2_outs: list[str] = []
    t2_lens: list[int] = []
    for s in range(0, len(t2_prompts), batch_size):
        enc = tokenizer(t2_prompts[s : s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1280).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens_t2,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        plen = enc["input_ids"].shape[1]
        for row in gen[:, plen:]:
            npad = row[row != tokenizer.pad_token_id]
            t2_lens.append(int(npad.shape[0]))
            t2_outs.append(tokenizer.decode(npad, skip_special_tokens=False))

    n_tot = max(len(t2_outs), 1)
    if fname == "F1_ChatML":
        t2_clean = sum("<|im_end|>" in t for t in t2_outs) / n_tot
        t2_bad = sum(("User:" in t or "<|im_start|>user" in t) for t in t2_outs) / n_tot
    else:
        t2_clean = sum(n < max_new_tokens_t2 for n in t2_lens) / n_tot
        t2_bad = sum("### Instruction:" in t for t in t2_outs) / n_tot

    return {
        "t2_clean_stop_rate": round(t2_clean, 4),
        "t2_fake_turn_or_loop_rate": round(t2_bad, 4),
        "t2_mean_tokens": round(float(np.mean(t2_lens)) if t2_lens else 0.0, 2),
        "transcripts": [
            {
                "instruction": examples[i].get("instruction", ""),
                "turn1": t1_outs[i],
                "turn2": t2_outs[i],
                "t2_tokens": t2_lens[i],
            }
            for i in range(len(examples))
        ],
    }


def parse_judge_json(raw_text: str) -> dict[str, int]:
    """Parse 1-5 scores from LLM judge output with safe fallback."""
    match = re.search(r"\{[^{}]*\}", raw_text, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                out = {}
                for k in ("relevance", "fluency", "completeness", "overall"):
                    val = int(round(float(obj.get(k, 1))))
                    out[k] = min(5, max(1, val))
                return out
        except Exception:
            pass
    nums = [min(5, max(1, int(x))) for x in re.findall(r"\b([1-5])\b", raw_text)]
    if len(nums) >= 4:
        return {"relevance": nums[0], "fluency": nums[1], "completeness": nums[2], "overall": nums[3]}
    if nums:
        return {"relevance": nums[0], "fluency": nums[0], "completeness": nums[0], "overall": nums[-1]}
    return {"relevance": 1, "fluency": 1, "completeness": 1, "overall": 1}


@torch.inference_mode()
def run_local_judge_block(
    generations_path: Path | str,
    *,
    judge_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Score all saved full responses with Qwen2.5-7B-Instruct (device_map='balanced')."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gen_data = json.loads(Path(generations_path).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(judge_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    judge = AutoModelForCausalLM.from_pretrained(
        judge_model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="balanced" if torch.cuda.device_count() > 1 else "auto",
    )
    judge.eval()
    device = next(judge.parameters()).device

    rubric = (
        "You are a strict evaluation judge. Rate the assistant response to the user instruction on a 1-5 scale "
        "for relevance, fluency, completeness, and overall helpfulness. "
        "Penalize repetition loops, prompt echoing, fake follow-up turns, or empty/cutoff stubs with a 1. "
        'Reply ONLY with JSON: {"relevance": int, "fluency": int, "completeness": int, "overall": int}.'
    )

    judge_summary: dict[str, Any] = {}
    try:
        for key, items in gen_data.items():
            prompts: list[str] = []
            for entry in items:
                instr = entry["instruction"]
                resp = entry["response"].split("<|im_end|>")[0].strip()
                user_msg = f"{rubric}\n\nInstruction:\n{instr}\n\nResponse:\n{resp[:1500]}"
                if hasattr(tokenizer, "apply_chat_template"):
                    prompts.append(
                        tokenizer.apply_chat_template(
                            [{"role": "user", "content": user_msg}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                else:
                    prompts.append(user_msg + "\nJSON:")

            scores_list: list[dict[str, int]] = []
            for s in range(0, len(prompts), batch_size):
                enc = tokenizer(prompts[s : s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
                gen = judge.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                plen = enc["input_ids"].shape[1]
                for row in gen[:, plen:]:
                    txt = tokenizer.decode(row, skip_special_tokens=True)
                    scores_list.append(parse_judge_json(txt))

            overall_vals = [x["overall"] for x in scores_list]
            rel_vals = [x["relevance"] for x in scores_list]
            flu_vals = [x["fluency"] for x in scores_list]
            comp_vals = [x["completeness"] for x in scores_list]
            judge_summary[key] = {
                "n": len(scores_list),
                "overall_mean": round(float(np.mean(overall_vals)), 3) if overall_vals else 0.0,
                "overall_std": round(float(np.std(overall_vals)), 3) if overall_vals else 0.0,
                "relevance_mean": round(float(np.mean(rel_vals)), 3) if rel_vals else 0.0,
                "fluency_mean": round(float(np.mean(flu_vals)), 3) if flu_vals else 0.0,
                "completeness_mean": round(float(np.mean(comp_vals)), 3) if comp_vals else 0.0,
            }
    finally:
        free_model_memory(judge)
    return judge_summary


def load_checkpoint(path: Path | str, *, reset: bool = False) -> dict[str, Any]:
    p = Path(path)
    if reset or not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def save_checkpoint(path: Path | str, data: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_generations(
    gen_path: Path | str,
    condition_key: str,
    examples: Sequence[Mapping[str, Any]],
    responses: Sequence[str],
) -> None:
    """Persist full un-truncated generated responses for Block E judging."""
    data = load_checkpoint(gen_path, reset=False)
    data[condition_key] = [
        {
            "instruction": (ex.get("instruction") or ex.get("question") or "")
            + (f" {ex['input']}" if ex.get("input") else ""),
            "response": resp,
        }
        for ex, resp in zip(examples, responses)
    ]
    save_checkpoint(gen_path, data)
