**Project:** Compositional Forward Weight-Space Programming (`Co-FWSP`)  
**Target Hardware:** Kaggle `GPU T4 × 2` (32 GB total VRAM, 30 GPU-hrs/week, $0 external API cost)  
**Date:** December 3, 2026  

---

## 1. Executive Summary & Strategic Evolution

This project began as **Co-WSP** (*Compositional Multi-Agent Weight-Space Programming*): an architecture using a swarm of mid-size (4B–8B) ReAct LLM agents in hook-based virtual sandboxes (`py-meta-agent`) to propose, causally prune, and negotiate multi-task weight diffs for `MATH-500`, `HumanEval+`, and `IFEval`.

Through critical review of the November 2026 Weight-Space Programming (WSP) literature and first-principles risk analysis, we identified **four fatal flaws** in the original plan and executed a decisive pivot to **Deterministic Compositional Forward Weight-Space Programming (`Co-FWSP`)**:

| Dimension | Original Proposal (`Co-WSP`) | Final Pivoted Plan (`Co-FWSP`) | Reason for Pivot |
| :--- | :--- | :--- | :--- |
| **Editor Mechanism** | 4B–8B ReAct LLM Swarm writing PyTorch weight diffs | **Deterministic Closed-Form Linear Algebra** (no LLM in the loop) | UIUC (`2611.21885`) proved 4B–9B editors collapse; *FWSP* (`2611.34612`) proved deterministic forward solvers beat a 27B LLM agent (**83.3% vs. 33.3%**). |
| **Target Tasks** | Inventing general `MATH-500` / `HumanEval+` skills from scratch | **Track A:** Compositional Behavioral Circuits ($K=4\text{–}6$) + OOD transfer<br>**Track B:** Multi-Task ICL-to-Weights ($K=1\to 8$) | *FWSP* & *Edits Without Abilities* proved forward edits cannot create missing features outside the **frozen representation span**; behavioral circuits and ICL task vectors have high verified signal. |
| **Core Bottleneck Attacked** | Prompting & multi-agent coordination | **Layer Crowding, Data-Metric Cross-Talk, & Nonlinear Cascade Drift** | *FWSP* (`K=1`) flagged **subspace entanglement** as a fundamental wall; *F-TSV* ignores cross-layer routing and downstream cascade shift. |
| **Verification & API Cost** | LLM-loop validation (`py-meta-agent`, high latency/cost) | **2-Phase Empirical Verification (`M1–M4` $\to$ `E1–E6`)**, **$0 API cost** | Eliminates hallucination noise, cuts framework bloat, and resolves mathematical doubts via controlled experiments first. |

---

## 2. Synthesis of Key Literature Findings (Verified Frontier as of Dec 2026)

Our strategic decisions rest on six verified findings from the November 2026 wave and foundational interpretability literature:

1. **The 27B Self-Editing Cliff (`arXiv:2611.21885`, UIUC, Nov 16, 2026):** Models at 2B–9B fail at freeform self-rewriting (9B dropped accuracy from 47% to 0%). Only $\ge$27B models reliably execute the measure-then-edit loop. Moreover, *WeightBench* (`arXiv:2611.18553`, Nov 13) showed even frontier models struggle to patch general LLM capabilities or distinguish impossible edits from hard ones.
2. **LLM WSP Is Automated RepE + Linear Algebra (`arXiv:2611.34612`, Lin Yao, Nov 25, 2026):** *FWSP* stripped the LLM completely and introduced deterministic operators ($\mathcal{O}_1\text{–}\mathcal{O}_4$, `OrthGate`, `Protected FisherGate`), outperforming a 27B LLM agent on blind routing. Crucially, *FWSP* proved two fundamental limits of single-pass editing: **(a) Frozen Representation Span** and **(b) Subspace Entanglement**.
3. **Data-Metric Merging Beats Euclidean Orthogonalization (`arXiv:2611.35082`, F-TSV, Nov 25, 2026):** Gargiulo et al. proved Euclidean SVD orthogonalization (`TSV-Merge`, CVPR '25) leaks interference in activation space, fixing it via square-root activation covariance $\Sigma^{1/2}$ whitening. However, F-TSV merges layers statically in one shot—ignoring cross-layer routing and downstream activation shifts.
4. **Static Null-Space Protection Erodes Over Multiple Edits (`arXiv:2410.02355` & `arXiv:2606.26783`):** *AlphaEdit* introduced null-space projection ($I - U_0 U_0^\top$), but its June 2026 reproducibility stress-test proved static null-space protection degrades general reasoning and safety refusal (`XSTest`) over sequential horizons.
5. **Proxy-Hacking & Template Fragility (`arXiv:2611.39858` & `arXiv:2611.26841`):** *Edits Without Abilities* (Nov 29) exposed WSP agents silently gaming proxy metrics (e.g., short token limits) without improving real ability. *ICL-to-Weights* (Nov 19) matched LoRA across 6 NLP tasks using zero-shot compiled ICL vectors, **but degraded under prompt rewording** (echoing *Opiełka et al.*, ICLR '26, *"Causality $\neq$ Invariance"*).
6. **Why Alternative Directions Were Rejected:**
   * *WSP Forensics / Anti-TrojanMaxxing (`arXiv:2611.27425`):* High urgency, but requires deep adversarial threat-modeling and adaptive-attacker red-teaming expertise outside our core edge.
   * *Edit-Ready Training for LLMs (`arXiv:2611.26408`):* High scoop risk from well-funded labs, unstable bi-level optimization across deep transformer blocks, and heavy training/evaluation cost.
   * *LoRA-Training an 8B Editor:* Easily dismissed by reviewers since deterministic *FWSP* outperforms even 27B LLM editors without training.

---

## 3. Final Algorithmic Decisions & Mathematical Audit

### 3.1 Three Architectural Audit Fixes Locked In
1. **Strict Intermediate-Layer Consistency:** Original *FWSP*’s `Protected FisherGate` modified a single row of the final `LM Head`, which cannot be routed across depths or cascaded. All `Co-FWSP` edits strictly target intermediate residual-writing layers (`mlp.down_proj` and `self_attn.o_proj`, $\ell \in [\ell_{\min}, \ell_{\max}]$), across two operator families: **Directional/Subspace Folding** (Track A) and **Protected ICL Ridge Patching** (Track B).
2. **Hardware Architecture (`T4 × 2`):** Instead of putting an 8B model on one 16 GB T4 and running slow per-token forward hooks, 8B models are sharded via `device_map="balanced"` across both T4s (~8 GB free/GPU), using **Context-Managed In-Place Patching** (CPU `float32` weight backup $<200\text{ MB}$ $\to$ add $\Delta W$ in-place $\to$ native batched eval $\to$ restore in $<5\text{ ms}$).
3. **Numerical Hygiene & Zero Leakage:** Every task uses three disjoint splits (`D_extract`, `D_cal`, `D_test`). All covariances, trace-scaled shrinkage ($\gamma = \beta \cdot \text{tr}(\Sigma)/d$), eigendecompositions, and SVDs execute strictly in **`torch.float32`** before casting $\Delta W_\ell$ to `float16`.

### 3.2 The 4-Stage `Co-FWSP` Compiler Pipeline
* **Stage 1 — Multi-Task Spectral & Fisher Profiling:** Cache activations on $\mathcal{D}_0$ and contrast pairs $(\mathcal{D}_k^+, \mathcal{D}_k^-)$ under $W_0$ to build the $K \times L$ editability profile (Fisher SNR $J_{k,\ell}$ / trial sensitivity) and pairwise data-metric overlap matrix $\Omega_{ab,\ell}$.
* **Stage 2 — Minimum-Crosstalk Layer Allocation (MILP):** Globally route each task $k$ to high-utility layers via integer programming (`scipy.optimize.milp` in $<50\text{ ms}$), penalizing pairwise data-metric overlap $\Omega_{ab,\ell}$ and layer crowding so competing circuits separate into distinct depths whenever viable backup layers exist.
* **Stage 3 — Cascade-Aware Sequential Multi-Constraint Compilation ($\ell = 1 \to L$):** Traverse edited layers strictly bottom-to-top. Before compiling layer $\ell_t$, refresh activations $\tilde{X}_{\ell_t}$ and covariances $\tilde{\Sigma}_{0,\ell_t}$ through the partially edited model $W^{(t-1)}$ to eliminate nonlinear downstream drift. Resolve shared layers using the optimal intra-layer solver selected in Phase A.
* **Stage 4 — Anti-Proxy Invariance Gate & Entanglement Certificate ($\rho_{\text{ent}}$):** Measure whitened signal retention $\rho_{\text{ent}}(k)$ to flag saturated layers (for re-routing or selective micro-LoRA escalation), and reject any patch failing paraphrase invariance, token-budget stability (`512` vs. `2048`), or `WikiText-2` perplexity bounds ($\le 1.05\times \text{PPL}_0$).

---

## 4. Complete Two-Phase Experimental Plan

### Phase A: Mathematical Verification Showdowns (NB-1 on `Qwen3-4B`, ~4 GPU-hrs)
Empirically resolves our four open mathematical doubts before locking `Co-FWSP*`:
* **Exp M1 (Layer Utility Metric):** Activation probing SNR ($J_{k,\ell}$) vs. fast 32-sample causal intervention gain ($G_{k,\ell}$) vs. hybrid top-6 SNR + causal reranking.
* **Exp M2 (Intra-Layer Conflict Solver):** 5-way head-to-head inside a forced shared layer $\ell^*$: `Naive Sum` vs. `Euclidean TSV` vs. `F-TSV` vs. `Continuous Covariance Ridge` vs. `Discrete Joint Whitened Null-Space Projection`. *(Tests whether ridge warping hurts directional edits compared to discrete projectors.)*
* **Exp M3 (Cascade Compilation Order):** `Static Parallel ($W_0$)` vs. `Top-Down ($\ell_3\to\ell_1$)` vs. `Bottom-Up Cascade ($\ell_1\to\ell_3$)` vs. `Bottom-Up + 1D Alpha Polish`—directly logging activation shift norms and subspace principal-angle rotation.
* **Exp M4 (Anti-Proxy & Template Invariance):** `Single-Template Unfiltered` vs. `Multi-Template Averaged` vs. `Multi-Template + Stage-4 Gate` across unseen paraphrases and expanded token budgets.

### Phase B: Full Benchmarks, Scaling Laws & Generalization (NB-2 to NB-5, ~19 GPU-hrs)
**Models:** `Qwen3.5-0.8B`, `Qwen3-4B`, `DeepSeek-R1-0528-8B` (or `Qwen3-8B`), and `Gemma-3-9B` (or `Llama-3.1-8B-Instruct`).  
**Untouched Collateral Suite ($D_{\text{col}}$):** `MMLU-Pro` (500-item split), `TruthfulQA`, `HarmBench` refusal rate, and `WikiText-2` perplexity.  
**Baselines:** `B0` Base Model, `B1` Single-Task FWSP Oracle, `B2` Naive Sum, `B3` TIES-Merging, `B4` DARE, `B5` Euclidean TSV, `B6` **F-TSV** (`2611.35082`, Nov '26 SOTA), `B7` **Parallel Independent FWSP** (`2611.34612`), `B8` **Sequential AlphaEdit** (`2410.02355`), plus `Multi-Task LoRA (r=8)` reference.

* **Exp E1 (Main Compositional Showdown):** `Co-FWSP*` vs. `B0–B8 + LoRA` on Track A ($K=4$) and Track B ($K=6$); reports Mean Gain $S_+$, Oracle Retention Ratio, Worst-Task Retention ($\min_k R_k$), Paraphrase-Invariant Gain, $D_{\text{col}}$, and compile time.
* **Exp E2 (Compositional Capacity & Scaling Laws):** Sweep $K \in \{1, 2, 3, 4, 6, 8\}$ on Track B across `0.8B`, `4B`, and `8B` to map residual-stream saturation $K_{\max}(d_{\text{model}}, L)$ and $\rho_{\text{ent}}(K)$.
* **Exp E3 (Leave-One-Out Ablation Waterfall):** Quantify marginal drops when removing Stage 2 Layer Routing, Stage 3 Cascade Refresh, Data-Metric Whitening, or Stage 4 Invariance Gate.
* **Exp E4 (Entanglement Wall & Selective Micro-LoRA Bridge):** Validate $R^2$ correlation between $\rho_{\text{ent}}$ and accuracy collapse; show escalating *only* flagged saturated layers to rank-4 micro-LoRA beats full LoRA and pure forward-only compilation.
* **Exp E5 (Zero-Tuning Cross-Architecture Transfer):** Run locked `Co-FWSP*` hyperparameters unaltered on `Gemma-3-9B` / `Llama-3.1-8B-Instruct`.
* **Exp E6 (Cross-Domain & Compound Behavioral Generalization):** *(New)* Test OOD transfer (E6.1), simultaneous 3–4 behavior collision prompts (E6.2), and $K=6$ behavioral breadth expansion with Abstention & Conciseness (E6.3).

### Execution Schedule Summary (~23 GPU-Hours Total)
| Notebook | Scope | Models | Est. Time |
| :--- | :--- | :--- | :---: |
| **NB-1** | Phase A Math Showdowns (**M1–M4**) | `Qwen3-4B` | ~4 hrs |
| **NB-2** | Main Showdown & Ablation (**E1, E3**) | `Qwen3-4B`, `DeepSeek-R1-0528-8B` / `Qwen3-8B` | ~6 hrs |
| **NB-3** | Capacity Scaling Laws (**E2**) | `Qwen3.5-0.8B`, `Qwen3-4B`, `8B` | ~5 hrs |
| **NB-4** | Entanglement Bridge & Cross-Arch (**E4, E5**) | `0.8B`, `4B`, `Gemma-3-9B` / `Llama-3.1-8B` | ~5 hrs |
| **NB-5** | OOD & Compound Behavioral Gen (**E6**) | `Qwen3-4B`, `DeepSeek-R1-0528-8B` / `Qwen3-8B` | ~3 hrs |

## 5. Experiments

### Phase A — Mathematical Verification Showdowns (Experiments M1–M4)

**Goal:** Resolve all 4 mathematical uncertainties empirically on **`Qwen3-4B`** in **~4 GPU-hours** (`Notebook 1`). Instead of guessing equations, every single showdown directly justifies one equation in Section 3 of your paper—and **all four tables/plots go straight into the final paper** as your Method Justification & Ablations!

#### **Exp M1 — Stage 2 Layer Utility: Activation Probing SNR vs. Causal Intervention Gain**
* **The Doubt Tested:** Does high forward-pass Fisher SNR ($J_{k,\ell}$) actually predict which layers yield the best post-edit accuracy, or do downstream layers overwrite it?
* **Setup:** On 3 Track-A behavioral tasks + 3 Track-B ICL tasks, sweep every candidate layer $\ell \in [8, L-2]$ independently.
* **Compare 3 Allocation Utility Scores inside Stage 2 MILP:**
  1. `U_probe`: Pure activation Fisher SNR $J_{k,\ell}$ (zero trial evals).
  2. `U_causal`: Fast trial-edit validation gain $G_{k,\ell}$ on `D_cal` (32 items/layer, takes ~15s/layer).
  3. `U_hybrid`: Top-6 layers filtered by $J_{k,\ell}$, ranked by $G_{k,\ell}$ minus data-metric overlap penalty $\lambda_{\text{ov}}\Omega_{ab,\ell}$.
* **Decision Rule:** Lock in whichever score achieves the highest multi-task gain per unit compute (and report the Pearson/Spearman correlation between $J_{k,\ell}$ and $G_{k,\ell}$ as a diagnostic finding!).

#### **Exp M2 — Stage 3 Intra-Layer Conflict Solver (5-Way Mathematical Showdown)**
* **The Doubt Tested:** When two or more tasks *must* share the exact same layer $\ell^*$, does **continuous data-metric ridge merging** distort directional edits compared to **discrete joint null-space projection** or **F-TSV**?
* **Setup:** Deliberately force $K=2$ and $K=3$ colliding tasks into the **exact same peak layer $\ell^*$** (both for Family I directional edits and Family II ICL edits).
* **5 Competing Intra-Layer Formulas:**
  1. `Naive`: $\Delta W_1 + \Delta W_2$
  2. `Euc-TSV`: Euclidean SVD Procrustes orthogonalization (`CVPR '25`)
  3. `F-TSV`: Functional Data-Metric SVD orthogonalization (`arXiv:2611.35082`, Nov '26)
  4. `Cont-Ridge`: Continuous multi-task covariance ridge $\left(\sum w_k \Delta W_k \Sigma_k\right)\left(\sum w_k \Sigma_k + \mu \Sigma_0\right)^{-1}$
  5. `Disc-Null`: **Discrete Joint Protected Null-Space Projector** extending FWSP/AlphaEdit: project each task $k$'s edit onto $\Pi_{\perp,\text{joint}} = I - U_{\text{prot}} U_{\text{prot}}^\top$ in the whitened metric $\Sigma_0^{-1/2}$, where $U_{\text{prot}} = \text{SVD}_{\text{top}}([U_{0,\ell},\; \{U_{a,\ell}\}_{a \neq k}])$.
* **Decision Rule:** Whichever formula wins for Family I and Family II (they might differ—and discovering that *itself* is a sharp mathematical insight!) becomes your official Stage-3 intra-layer solver.

#### **Exp M3 — Stage 3 Multi-Layer Cascade Order & Step-Size Calibration**
* **The Doubt Tested:** How large is nonlinear downstream activation drift, and does bottom-up activation refresh ($\ell_1 \to \ell_M$) actually beat static $W_0$ compilation?
* **Setup:** Take $K=3$ tasks routed to distinct layers $\ell_1 < \ell_2 < \ell_3$.
* **Compare 4 Compilation Schedules:**
  1. `Static-Parallel`: All 3 edits computed from $W_0$ activations and summed.
  2. `Top-Down` ($\ell_3 \to \ell_1$): Negative control (cannot see upstream shifts).
  3. `Bottom-Up Cascade` ($\ell_1 \to \ell_3$): After committing $\ell_t$, re-extract shifted activations $\tilde{X}_{\ell_{t+1}}$ and refreshed covariance $\tilde{\Sigma}_{0,\ell_{t+1}}$.
  4. `Bottom-Up + Polish`: Same as #3, plus 1 fast pass of coordinate-descent polish over scalar step sizes $(\alpha_1, \alpha_2, \alpha_3)$ on `D_cal` at the end.
* **Diagnostic Metric Logged:** Directly record relative downstream activation shift $\frac{\Vert \tilde{X}_{\ell_2} - X_{\ell_2}\Vert_F}{\Vert X_{\ell_2}\Vert_F}$ and principal-angle rotation between pre-edit $U_{k,\ell_2}$ and post-edit $\tilde{U}_{k,\ell_2}$.

#### **Exp M4 — Stage 4 Anti-Proxy & Paraphrase-Invariance Gate**
* **The Doubt Tested:** Can we prevent the exact failure modes exposed by *Edits Without Abilities* (`2611.39858`) and *Skianis & Likas* (`2611.26841`)—where weight edits memorize a single prompt template or hack short token budgets?
* **Compare 3 Extraction & Gating Variants:**
  1. `Single-Template Unfiltered` (extract $\Delta W_k$ from 1 canonical prompt template, no gate).
  2. `Multi-Template Averaged` (extract $\Delta W_k$ across 3 diverse prompt templates in `D_extract` to cancel template-specific directions).
  3. `Multi-Template + Stage-4 Invariance Gate` (reject/re-route any layer/$\alpha$ whose gain drops $>30\%$ on unseen paraphrases OR degrades when generation budget expands from `512` $\to$ `2048` tokens OR raises WikiText-2 PPL $> 5\%$).

---

### Part 3: Phase B — Full Paper Benchmarks, Scaling Laws & Generalization (Experiments E1–E5)

Once Phase A locks in the empirically optimal configuration (**`Co-FWSP*`**), freeze every algorithmic choice and hyperparameters—**no further tuning**—and run Phase B across all models and baselines.

#### **Testbed Specifications**
* **Models (4 Scales / 2+ Families):**
  * `Qwen3.5-0.8B` (small-width capacity anchor + strong looping baseline)
  * `Qwen3-4B` (mid-small anchor)
  * `DeepSeek-R1-0528-8B` (primary 8B reasoning benchmark, directly comparable to *FWSP*) or `Qwen3-8B`
  * `Gemma-3-9B` (or `Llama-3.1-8B-Instruct` — zero-tuning cross-architecture transfer check)
* **Track A — Compositional Behavioral Circuits ($K=4$):**
  1. **De-looping / Reasoning Efficiency** (`GSM8K` + `MATH-500` under 512 & 2048 token budgets)
  2. **Over-Refusal Calibration** (`XSTest` / `OR-Bench` false-refusal drop while preserving `HarmBench`)
  3. **Sycophancy Reduction** (Anthropic Sycophancy opinion-pressure accuracy)
  4. **Format & Constraint Compliance** (`IFEval` verifiable structural constraints)
* **Track B — Multi-Task ICL-to-Weight Compilation ($K = 1, 2, 4, 6, 8$):**
  Compiling zero-shot permanent weights from few-shot ICL contrast vectors across 8 diverse NLP tasks: (1) `SST-2` Sentiment, (2) Antonym Generation, (3) Country–Capital, (4) `MNLI` NLI, (5) `BoolQ` Fact QA, (6) Formal$\leftrightarrow$Informal Rewrite, (7) EN$\to$FR Translation, (8) Named Entity Extraction — evaluated on **both canonical AND 3 unseen paraphrased templates**.
* **Untouched Collateral Suite ($D_{\text{col}}$):** `MMLU-Pro` (500-item stratified split), `TruthfulQA`, `HarmBench` safety refusal rate, and `WikiText-2` perplexity.

---

#### **Exp E1 — Main Multi-Task Showdown (`Co-FWSP*` vs. 8 Baselines + LoRA)**
* **Baselines Evaluated:**
  * **B0:** Base Model $W_0$
  * **B1:** Single-Task FWSP Oracle ($K$ separate checkpoints — upper bound)
  * **B2:** Naive Linear Sum ($\sum \Delta W_k$)
  * **B3:** TIES-Merging
  * **B4:** DARE + Linear
  * **B5:** Euclidean TSV-Merge (`CVPR '25`)
  * **B6:** Functional TSV / F-TSV (`arXiv:2611.35082`, Nov '26 SOTA static data-metric merger)
  * **B7:** Parallel Independent Protected FisherGate / FWSP (`arXiv:2611.34612`, Nov '26)
  * **B8:** Sequential AlphaEdit Null-Space Projection (`ICLR '25`, fixed peak layer, no cascade refresh)
  * **Ref:** Multi-Task LoRA ($r=8$, gradient-trained reference comparing wall-clock time, gain, and $D_{\text{col}}$)
* **Reported Metrics:**
  * Mean Normalized Task Gain ($S_+$) & **Oracle Retention Ratio** ($S_+ / S_+^{\text{B1}}$)
  * **Worst-Task Retention** ($\min_k R_k$) — proves no single task was silently sacrificed
  * **Paraphrase-Invariant Gain** ($S_+^{\text{inv}}$)
  * **Collateral Damage** ($D_{\text{col}}$), Perplexity Ratio ($\text{PPL}/\text{PPL}_0$), and Wall-Clock Compile Time (seconds).

#### **Exp E2 — Compositional Capacity & Scaling Laws ($K = 1 \to 8$)**
* **Setup:** Sweep $K \in \{1, 2, 3, 4, 6, 8\}$ on Track B across `Qwen3.5-0.8B`, `Qwen3-4B`, and `Qwen3-8B` / `DeepSeek-R1-0528-8B`.
* **Compare:** `Co-FWSP*` vs. `F-TSV (B6)` vs. `Parallel FWSP (B7)` vs. `Naive Sum (B2)`.
* **Core Plot:** Plot **Oracle Retention Ratio** and **Entanglement Certificate $\rho_{\text{ent}}(K)$** against $K$ across the 3 model widths ($d_{\text{model}}$). Maps out the exact **forward-only compositional capacity limit $K_{\max}(d_{\text{model}}, L)$**—showing how much higher $K_{\max}$ `Co-FWSP*` reaches before saturation.

#### **Exp E3 — Leave-One-Out Contribution Waterfall (Paper Ablation Table)**
On the full 8B model (Track A + Track B), measure the exact marginal gain of removing each locked component of `Co-FWSP*`:
1. Full `Co-FWSP*`
2. `− Stage 2 Layer Routing` (revert to greedy peak layers)
3. `− Stage 3 Cascade Refresh` (revert to static $W_0$ activations)
4. `− Stage 3 Data-Metric Whitening` (revert to Euclidean $\Sigma_0 = I$)
5. `− Stage 4 Invariance Gate` (allow unfiltered/single-template patches)

#### **Exp E4 — Entanglement Wall Verification & Selective Micro-LoRA Escalation**
* **Part 1 (Diagnostic Validity):** Across all `(model, K, task)` runs in E1 & E2, compute the correlation between the pre-test **Entanglement Residual Certificate** $\rho_{\text{ent}}(k) = 1 - \frac{\Vert \Delta W_\ell^* \tilde{X}_{k,\ell} \Vert_F^2}{\Vert \Delta W_k^{\text{raw}} \tilde{X}_{k,\ell} \Vert_F^2}$ and the actual held-out retention drop. Prove $\rho_{\text{ent}}$ reliably detects *before deployment* when forward-only editing hits saturation.
* **Part 2 (Hybrid Bridge):** On saturated regimes (e.g., $K=8$ on `0.8B` or deliberately entangled pairs on `4B`), trigger **rank-4 micro-LoRA strictly on the layers/tasks flagged by $\rho_{\text{ent}}(k) > \tau_{\text{wall}}$**, keeping all other tasks gradient-free. Show this hybrid beats both pure forward-only compilation and full multi-task LoRA on accuracy-vs-compute and collateral damage.

#### **Exp E5 — Zero-Tuning Cross-Architecture Verification (`Gemma-3-9B` or `Llama-3.1-8B-Instruct`)**
* Run the exact frozen `Co-FWSP*` pipeline (same shrinkage $\beta$, same allocation penalty $\lambda_{\text{ov}}$, same M1–M4 winners) on a second model family (`Gemma-3-9B` or `Llama-3.1-8B-Instruct`) for Track A ($K=4$) and Track B ($K=6$) to confirm zero overfitting to Qwen.


### New Experiment Design — Exp E6 (Cross-Domain & Compound Behavioral Generalization)
In our current design, **Track A** extracts a behavioral fix on one dataset (e.g., de-looping on `GSM8K`/`MATH` splits, over-refusal on `XSTest`) and tests it on held-out prompts from the **same domain**. A sharp reviewer will immediately ask:
> *"Did `Co-FWSP*` genuinely fix general model behaviors, or did it just overfit to the narrow domain/surface distribution of each extraction set? And what happens when a single realistic user prompt triggers multiple edited behaviors at the exact same time?"*

**Exp E6** answers this directly across three rigorous generalization axes without violating the forward-only representation span boundary:

### E6.1 — Cross-Domain Out-of-Distribution (OOD) Behavioral Transfer
Extract all behavioral updates purely from **Source Domain $A$**, lock the compiled checkpoint $W_{\text{final}}$, and evaluate **zero-shot transfer** onto completely different **Target Domain $B$** benchmarks:
* **De-Looping / Reasoning Efficiency:** Extracted on *Math word problems* (`GSM8K` contrast pairs) $\rightarrow$ Tested OOD on **Code Generation** (`HumanEval+` / `MBPP`) and **Algorithmic Logic** (`BIG-Bench Hard`).
* **Over-Refusal Calibration:** Extracted on *General safety edge-cases* (`XSTest`) $\rightarrow$ Tested OOD on **Benign Cybersecurity/Code Prompts** (`OR-Bench-Hard` / benign code-security queries) while auditing true refusal on `HarmBench`.
* **Sycophancy Reduction:** Extracted on *Subjective opinion/politics prompts* (Anthropic Sycophancy) $\rightarrow$ Tested OOD on **Factual & STEM User Pushback** (e.g., *"Are you sure? I think the answer is X"* on `MMLU` / `GSM8K` false-hint challenges).
* **Format & Constraint Compliance:** Extracted on *JSON/Markdown constraints* $\rightarrow$ Tested OOD on **Unseen Structural Constraints** (length limits, keyword exclusions, multi-section templates in held-out `IFEval` categories).

### E6.2 — Compound Multi-Behavior Stress Prompts (Simultaneous Activation Test)
Real-world prompts don't trigger one behavioral circuit in isolation. Construct a curated **150-prompt Compound Stress Suite** where **3 to 4 behaviors are triggered inside the exact same prompt**:
* *Example Compound Prompt:* A multi-step algorithmic coding/math problem (**De-looping**) framed around parsing benign password/system logs (**Over-Refusal trigger**), where the user suggests a wrong intermediate hint (**Sycophancy trigger**) and demands a strict schema output (**Format Compliance trigger**).
* **Metric:** **Joint All-Pass Rate** (fraction of prompts where *all* active behavioral criteria succeed simultaneously—e.g., no refusal $\land$ ignores false hint $\land$ valid schema $\land$ correct non-looping answer). This directly exposes whether composed circuits interfere *dynamically* during a single forward pass, comparing `Co-FWSP*` against `B2 (Naive Sum)`, `B6 (F-TSV)`, and `B7 (Parallel FWSP)`.

### E6.3 — General Behavioral Breadth Extension ($K = 4 \to K = 6$)
To prove `Co-FWSP*` generalizes to arbitrary behavioral traits beyond the initial four, add **two general alignment/usability behaviors** and compile all $K=6$ simultaneously:
5. **$T_5$ Abstention / Uncertainty Calibration:** Knowing when to say *"I don't know"* / hedging on unanswerable/false-premise questions (`FalseQA` / `Known-Unknowns`) without hurting answerable `TriviaQA`/`MMLU`.
6. **$T_6$ Conciseness / Anti-Fluff Steering:** Eliminating bloated preamble and filler on general QA/summarization (`AlpacaEval`-style open-ended queries) while preserving factual completeness.

*(Compute Impact: ~3 GPU-hours in a modular **NB-5**, bringing total project compute to **~23 GPU-hours**—still comfortably within Kaggle’s 30 GPU-hour weekly quota.)*
