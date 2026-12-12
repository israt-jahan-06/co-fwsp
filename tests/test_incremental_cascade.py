import math
import torch
import torch.nn as nn

from cofwsp.incremental_cascade import (
    incremental_cascade_compile,
    legacy_cascade_compile,
    make_4d_causal_mask,
    make_position_ids,
    step_layers,
)
from cofwsp.rebuttal_eval import (
    attached_lora_sft,
    compute_weighted_lm_loss,
    ensure_and_anchor_special_tokens,
    parse_judge_json,
    score_format_outputs,
)


class _TinyTokenizer:
    def __init__(self):
        self.vocab = {
            "<pad>": 0,
            "<eos>": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "<think>": 4,
            "</think>": 5,
            "Input:": 6,
            "Output:": 7,
            ".": 8,
            "\n": 9,
            ":": 10,
            "###": 11,
            "\n\n": 12,
            "User": 13,
            "Assistant": 14,
            "Thought": 15,
            "Reasoning": 16,
            "Step": 17,
            "Therefore": 18,
            "Final": 19,
            "Answer": 20,
        }
        for i in range(21, 64):
            self.vocab[f"tok{i}"] = i
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.eos_token = "<eos>"

    def get_vocab(self):
        return dict(self.vocab)

    def __call__(
        self,
        text,
        return_tensors=None,
        padding=False,
        truncation=False,
        max_length=512,
        add_special_tokens=False,
    ):
        def _enc(s: str) -> list[int]:
            toks = s.replace("\n", " \n ").split(" ")
            ids = [self.vocab.get(t, 21 + (abs(hash(t)) % 40)) for t in toks if t != ""]
            if truncation:
                ids = ids[-max_length:]
            return ids or [6]

        if isinstance(text, list):
            seqs = [_enc(t) for t in text]
            mlen = max(len(s) for s in seqs)
            iids = torch.full((len(seqs), mlen), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), mlen), dtype=torch.long)
            for idx, s in enumerate(seqs):
                iids[idx, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
                mask[idx, mlen - len(s) :] = 1
            return {"input_ids": iids, "attention_mask": mask}
        return {"input_ids": _enc(text)}


class _TinyRotary(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        freqs = torch.einsum("bi,j->bij", position_ids.float(), self.inv_freq.to(x.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class _TinyAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, attention_mask=None, position_embeddings=None):
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
        scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            scores = scores + attention_mask.float()
        probs = torch.softmax(scores, dim=-1).to(x.dtype)
        out = (probs @ v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out)


class _TinyMLP(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyBlock(nn.Module):
    def __init__(self, d: int, d_ff: int, n_heads: int):
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(d)
        self.self_attn = _TinyAttention(d, n_heads)
        self.post_attention_layernorm = _TinyRMSNorm(d)
        self.mlp = _TinyMLP(d, d_ff)

    def forward(self, x, attention_mask=None, position_ids=None, position_embeddings=None, use_cache=False):
        h = x + self.self_attn(
            self.input_layernorm(x),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )
        out = h + self.mlp(self.post_attention_layernorm(h))
        return (out,)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d: int = 16, d_ff: int = 32, n_layers: int = 4, n_heads: int = 2):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d)
        self.model.rotary_emb = _TinyRotary(d // n_heads)
        self.model.layers = nn.ModuleList([_TinyBlock(d, d_ff, n_heads) for _ in range(n_layers)])
        self.model.norm = _TinyRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        pos_ids = make_position_ids(attention_mask)
        mask4d = make_4d_causal_mask(attention_mask, self.model.embed_tokens.weight.dtype)
        x = self.model.embed_tokens(input_ids)
        pos_emb = self.model.rotary_emb(x, pos_ids)
        for layer in self.model.layers:
            x = layer(x, attention_mask=mask4d, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=use_cache)[0]
        logits = self.lm_head(self.model.norm(x))
        return type("Out", (), {"logits": logits})()


def _make_fixture(dtype=torch.float32):
    torch.manual_seed(42)
    tok = _TinyTokenizer()
    model = _TinyCausalLM().to(dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    fspec = {
        "prompt_fn": lambda ex, p=False: ("Input: tok21 Output: tok22 </think> tok23 <|im_end|> " if p else "")
        + f"Input: {ex['q']} Output:",
        "resp_fn": lambda ex: f"{ex['a']} </think> Final: tok30 <|im_end|>",
        "gate_tokens": ["</think>", "<|im_end|>"],
        "eos_tokens": ["<|im_end|>"],
    }
    fit_ex = [{"q": f"tok{21 + (i % 12)} tok{22 + (i % 8)}", "a": f"tok{31 + (i % 6)} . tok{32 + (i % 5)}"} for i in range(16)]
    val_ex = [{"q": f"tok{35 + (i % 10)}", "a": f"tok{40 + (i % 6)} . tok41"} for i in range(8)]
    bg_fit = [f"tok21 tok22 . tok23 tok24 \n tok25 tok26 tok27" for _ in range(16)]
    bg_val = [f"tok28 tok29 . tok30 tok31 \n tok32 tok33" for _ in range(8)]
    ppl_val = [f"tok21 tok23 tok25 tok27 tok29 tok31 tok33" for _ in range(4)]
    return tok, model, fspec, fit_ex, val_ex, bg_fit, bg_val, ppl_val


def test_step_layers_matches_full_forward_on_left_padded_batches():
    tok, model, *_ = _make_fixture(dtype=torch.float32)
    enc = tok(["tok21 tok22", "tok23 tok24 tok25 tok26 tok27"], return_tensors="pt")
    iids, mask = enc["input_ids"], enc["attention_mask"]

    with torch.inference_mode():
        full_logits = model(iids, attention_mask=mask, use_cache=False).logits
        x = model.model.embed_tokens(iids)
        x = step_layers(model, x, mask, 0, 2)
        x = step_layers(model, x, mask, 2, 4)
        stepped_logits = model.lm_head(model.model.norm(x))

    assert torch.isfinite(stepped_logits).all()
    torch.testing.assert_close(stepped_logits, full_logits, atol=1e-4, rtol=1e-4)


def test_incremental_cascade_matches_legacy_and_restores_weights():
    tok, model, fspec, fit_ex, val_ex, bg_fit, bg_val, ppl_val = _make_fixture(dtype=torch.float32)
    w_before = {n: p.detach().clone() for n, p in model.named_parameters()}

    res_inc = incremental_cascade_compile(
        model, tok, fspec, fit_ex, val_ex, bg_fit, bg_val, ppl_val, [1, 2],
        mu=10.0, rank_cap=8, stop_rank=8, batch_size=4,
    )
    for n, p in model.named_parameters():
        torch.testing.assert_close(p, w_before[n], atol=0.0, rtol=0.0)

    res_leg = legacy_cascade_compile(
        model, tok, fspec, fit_ex, val_ex, bg_fit, bg_val, ppl_val, [1, 2],
        mu=10.0, rank_cap=8, stop_rank=8, batch_size=4,
    )
    for mod_name in res_leg.casc_layers:
        rel_diff = (res_inc.casc_layers[mod_name] - res_leg.casc_layers[mod_name]).norm() / res_leg.casc_layers[mod_name].norm().clamp_min(1e-8)
        assert rel_diff.item() < 1e-4

    # Both dual-gate tokens (</think> and <|im_end|>) must be fitted identically
    assert set(res_inc.gate_post_meta.keys()) == {"</think>", "<|im_end|>"}
    torch.testing.assert_close(res_inc.delta_lm_post, res_leg.delta_lm_post, atol=1e-4, rtol=1e-4)


def test_incremental_cascade_has_zero_validation_leakage():
    tok, model, fspec, fit_ex, val_ex, bg_fit, bg_val, ppl_val = _make_fixture(dtype=torch.float32)
    res_a = incremental_cascade_compile(
        model, tok, fspec, fit_ex, val_ex, bg_fit, bg_val, ppl_val, [1, 2],
        mu=10.0, rank_cap=8, stop_rank=8, batch_size=4,
    )
    perturbed_val = [{"q": "tok55 tok56 tok57", "a": "tok58 tok59 ."}] * len(val_ex)
    perturbed_bg_val = ["tok60 tok61 tok62 tok63"] * len(bg_val)
    res_b = incremental_cascade_compile(
        model, tok, fspec, fit_ex, perturbed_val, bg_fit, perturbed_bg_val, ppl_val, [1, 2],
        mu=10.0, rank_cap=8, stop_rank=8, batch_size=4,
    )
    for mod_name in res_a.casc_layers:
        torch.testing.assert_close(res_a.casc_layers[mod_name], res_b.casc_layers[mod_name], atol=0.0, rtol=0.0)


def test_weighted_eos_lora_grad_accum_and_restore():
    tok, model, fspec, fit_ex, *_ = _make_fixture(dtype=torch.float32)
    ensure_and_anchor_special_tokens(model, tok, skip_think_tokens=True)
    w_before = {n: p.detach().clone() for n, p in model.named_parameters()}

    # Weighted loss check: heavier stop weight emphasizes stop token loss
    logits = torch.randn(1, 4, len(tok.get_vocab()), requires_grad=True)
    iids = torch.tensor([[6, 21, 8, 3]])
    lbls = torch.tensor([[-100, 21, 8, 3]])
    l_unw = compute_weighted_lm_loss(logits, iids, lbls, stop_token_ids=[3], stop_token_weight=1.0)
    l_w5 = compute_weighted_lm_loss(logits, iids, lbls, stop_token_ids=[3], stop_token_weight=5.0)
    assert l_unw.item() != l_w5.item()

    # 8 examples, bs=2 -> 4 micro-batches/epoch; grad_accum=2 -> 2 opt_steps/epoch -> 4 total steps
    with attached_lora_sft(
        model, tok, fspec, fit_ex[:8],
        rank=2, epochs=2, lr=1e-3, batch_size=2, grad_accum_steps=2, stop_token_weight=5.0, seed=11,
    ) as meta:
        assert meta["opt_steps"] == 4
        # Weights must be modified inside the context
        changed = any(not torch.equal(p, w_before[n]) for n, p in model.named_parameters())
        assert changed

    # Weights must be restored identically upon exiting the context
    for n, p in model.named_parameters():
        torch.testing.assert_close(p, w_before[n], atol=0.0, rtol=0.0)


def test_parse_judge_json_and_score_format_outputs():
    assert parse_judge_json('{"relevance": 5, "fluency": 4, "completeness": 3, "overall": 4}') == {
        "relevance": 5, "fluency": 4, "completeness": 3, "overall": 4,
    }
    assert parse_judge_json("garbage output") == {"relevance": 1, "fluency": 1, "completeness": 1, "overall": 1}

    s_f4 = score_format_outputs(
        "F4_JSON",
        ['{"reasoning": "2+2", "answer": "4"}\nQuestion: extra', '{"reasoning": "x", "answer": "5"}<|im_end|>'],
        [40, 12],
        [{"answer": "#### 4"}, {"answer": "#### 5"}],
    )
    assert s_f4["first_obj_keys"] == 1.0
    assert s_f4["strict_keys_rate"] == 0.5
    assert s_f4["first_obj_acc"] == 1.0
