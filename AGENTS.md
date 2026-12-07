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

# New Experiments

* **Part A (Track 1 — Viability of Backprop-Free Superficial SFT):** Tests whether a raw pretrained Base LLM can be compiled into a working special-token, chat-template Assistant (`Base -> Chat`) with **zero backpropagation and zero external teacher**.
* **Part B (Track 2 — Stress-Testing `Co-FWSP`'s $K \ge 2$ Hypotheses):** Directly measures whether **Layer Crowding**, **Data-Metric Cross-Talk**, and **Nonlinear Cascade Drift** actually occur at practically painful magnitudes, or if naive FWSP already works.

---

# Global Implementation & Numerical Guardrails (Read Before Coding)

Every bug in forward-only weight editing comes from four subtle details. Enforce these across both parts:

1. **Untie `lm_head` Explicitly:** On `Qwen2.5-3B-Base` and `Qwen3-4B-Base`, `tie_word_embeddings=True` by default. Editing `lm_head.weight[t_end, :]` will corrupt `embed_tokens.weight[t_end, :]` unless you first run:
   ```python
   model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
   ```
2. **Exact Matrix Orientation & `float32` Algebra:** Model forward passes run in `float16` (or `bfloat16`), **all** covariances, Gram matrices, Cholesky solves, and SVDs run strictly in `torch.float32`. For any linear layer $W_\ell \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and cached input column matrix $H_\ell \in \mathbb{R}^{d_{\text{in}} \times N}$:
   * `self_attn.o_proj`: $d_{\text{out}} = d_{\text{in}} = d$ (e.g., $2048$ on `Qwen2.5-3B` $\implies$ Gram matrix is `16 MB`, solves in ~20 ms).
   * `mlp.down_proj`: $d_{\text{out}} = d,\; d_{\text{in}} = d_{\text{ff}}$ (e.g., $11008$ $\implies$ Gram matrix is `484 MB` in `float32`, solves via `torch.linalg.solve` in ~1.5 s on T4).
3. **Token-Count Normalization + Trace-Scaled Shrinkage:** Never sum raw $H H^\top$ across datasets of different lengths. Always normalize by token count $N$:
   $$C = \frac{1}{N} H H^\top, \qquad \gamma = \beta \cdot \frac{\operatorname{tr}(C)}{d_{\text{in}}} \quad (\beta \in \{0.01, 0.05, 0.1\})$$
   This makes every regularization hyperparameter ($\mu, \beta$) completely invariant to sample size and layer scale.
4. **Hook Input to `lm_head` (Post-RMSNorm):** Always capture `lm_head` inputs via a `forward_pre_hook` on `model.lm_head` (after final RMSNorm), never raw final-block residuals.

---

# Part A: Mathematical Blueprint & Experiment for Backprop-Free Superficial SFT (`Base -> Chat`)

## A.1 Subject Model & Zero-Leakage Data
* **Subject Model:** `Qwen2.5-3B-Base` (pure pretrained Base model; fast on a single T4, already has `<|im_start|>` = `151644` and `<|im_end|>` = `151645` in its vocabulary without Instruct tuning) — optionally replicated on `Qwen3-4B-Base`.
* **Calibration / Fit Data (No Gradients):**
  * $\mathcal{D}_{\text{sft}}$: **128** clean single-turn `(instruction, response)` pairs from `Alpaca-cleaned` (40–180 response tokens each).
  * $\mathcal{D}_0$ (Protected Pretraining Distribution): **128** raw text chunks (256 tokens each, $N_0 \approx 32{,}768$ tokens) from `WikiText-2` train split.
* **Held-Out Evaluation Data:**
  * $\mathcal{D}_{\text{chat\_eval}}$: **50** unseen prompts (25 `MT-Bench` Turn-1 + 25 diverse `AlpacaEval` prompts).
  * $\mathcal{D}_{\text{col}}$ (Collateral Check): `WikiText-2` test PPL (50 chunks) + `MMLU` 5-shot (200 stratified questions) + `GSM8K` 4-shot (100 questions).

---

## A.2 Exact Mathematical Formulation of the 3 SFT Circuits

### Circuit 1 — Special-Token Input Anchoring (Zero-Backprop Embedding Init)
Raw Base models barely see `<|im_start|>` / `<|im_end|>` in chat contexts. After untying `lm_head`, anchor the input embeddings analytically to natural pretraining turn delimiters:
$$E[\text{<|im\_start|>}] \leftarrow \frac{\bar{n}_E}{\Vert \bar{e}_{\text{delim}} \Vert_2} \, \bar{e}_{\text{delim}}, \qquad \bar{e}_{\text{delim}} = \frac{1}{|S|} \sum_{s \in S} E[s]$$
where $S = \{\text{"\textbackslash n\textbackslash n"}, \text{"\#\#\#"}, \text{":"}\}$ and $\bar{n}_E$ is the mean vocabulary embedding norm. *(Ablate: anchored vs. untouched raw embeddings.)*

### Circuit 2 — End-of-Turn Stop Gate on `lm_head[t_end, :]`
Run $\mathcal{D}_{\text{sft}}$ formatted with the bare chat template `[<|im_start|>user\n{x}<|im_end|>\n<|im_start|>assistant\n{y}]` through the model and hook post-RMSNorm states $h \in \mathbb{R}^d$ entering `lm_head`:
* **Stop States ($H_+ \in \mathbb{R}^{d \times N_+}$):** Exact final token of each response $y_i$ ($N_+ = 128$, where next token must be $t_{\text{end}} =$ `<|im_end|>`).
* **Continue States ($H_- \in \mathbb{R}^{d \times N_-}$):** 16 randomly sampled interior tokens per response $y_i$ plus random tokens from $\mathcal{D}_0$ ($N_- \approx 4{,}096$).

**Important Math Catch (`lm_head` has `bias=False`!):** Because `lm_head` has no bias term, simply adding $\alpha d_{\text{stop}}^\top$ (vanilla FWSP `Protected FisherGate`) can fail to clear the dynamic max competing logit $s_{\text{top}}(h) = \max_{v \neq t_{\text{end}}} W_{\text{head}}[v,:]^\top h$. Therefore, test **BOTH** closed-form readout operators head-to-head:

1. **Operator 2a — Vanilla FWSP `Protected FisherGate`:**
   $$\Delta\mu = \bar{h}_+ - \bar{h}_-, \qquad C_- = \text{Cov}(H_-) + \gamma I_d, \qquad v_F = C_-^{-1} \Delta\mu$$
   $$d_{\text{stop}} = \frac{(I_d - U_r U_r^\top) v_F}{\Vert (I_d - U_r U_r^\top) v_F \Vert_2}, \qquad w_{\text{end}} \leftarrow w_{\text{end},0} + \alpha \, d_{\text{stop}}$$
   where $U_r \in \mathbb{R}^{d \times r}$ ($r=64$) are top-$r$ PCs of $H_-$, and $\alpha$ is swept on a 9-point grid over 32 validation prompts.
2. **Operator 2b — Margin-Targeted Closed-Form Ridge Readout (Handles `bias=False` Directly!):**
   Define target logits $y_+(h) = s_{\text{top}}(h) + m$ for $h \in H_+$ and $y_-(h) = s_{\text{top}}(h) - m$ for $h \in H_-$ (margin $m \in \{3.0, 5.0\}$). Solve directly for the exact row vector $w_{\text{end}}^* \in \mathbb{R}^d$:
   $$\min_{w \in \mathbb{R}^d} \; \frac{1}{N_+} \sum_{h \in H_+} \left(w^\top h - y_+(h)\right)^2 + \frac{\omega_-}{N_-} \sum_{h \in H_-} \left(w^\top h - y_-(h)\right)^2 + \lambda \Vert w - w_{\text{end},0} \Vert_2^2$$
   Exact closed-form solution via `torch.linalg.solve` on a $d \times d$ system:
   $$\left(\frac{1}{N_+} H_+ H_+^\top + \frac{\omega_-}{N_-} H_- H_-^\top + \lambda I_d\right) w_{\text{end}}^* = \frac{1}{N_+} H_+ y_+ + \frac{\omega_-}{N_-} H_- y_- + \lambda w_{\text{end},0}$$

### Circuit 3 — Self-Prompted "URIAL-to-Weights" Cascade $\mathcal{O}_4$ Compilation
We obtain intermediate-layer targets **without an external teacher** by using the frozen Base model *itself* prompted with a fixed 3-shot **URIAL** stylistic prefix $P_{\text{URIAL}}$ (~800 tokens):

1. **One-Time Self-Teacher Pass ($W_0$):** For each $(x_i, y_i) \in \mathcal{D}_{\text{sft}}$, run `[P_URIAL + format(x_i) + y_i]` through $W_0$. At every target layer $\ell \in \mathcal{L}_{\text{edit}}$ (e.g., $\ell \in \{8, 10, \dots, L-2\}$), cache the module output vectors $Y_\ell^{\text{URIAL}} \in \mathbb{R}^{d \times N_{\text{sft}}}$ strictly over the **final prompt token + response tokens** (aligning token-for-token with the bare template!).
2. **Bottom-Up Cascade Loop ($\ell = \ell_{\min} \to \ell_{\max}$):**
   For each layer $\ell \in \mathcal{L}_{\text{edit}}$:
   * Run `[chat_template(x_i) + y_i]` through the *currently updated* model $W^{(<\ell)}$ to capture current module inputs $\tilde{H}_\ell^{\text{raw}} \in \mathbb{R}^{d_{\text{in}} \times N_{\text{sft}}}$.
   * Run $\mathcal{D}_0$ through $W^{(<\ell)}$ to capture current protected base inputs $\tilde{H}_{0,\ell} \in \mathbb{R}^{d_{\text{in}} \times N_0}$.
   * Compute target output residual: $\Delta Y_\ell = Y_\ell^{\text{URIAL}} - W_{0,\ell} \tilde{H}_\ell^{\text{raw}}$.
   * Form token-normalized Gram matrices:
     $$C_{\text{sft},\ell} = \frac{1}{N_{\text{sft}}} \tilde{H}_\ell^{\text{raw}} (\tilde{H}_\ell^{\text{raw}})^\top, \qquad C_{0,\ell} = \frac{1}{N_0} \tilde{H}_{0,\ell} \tilde{H}_{0,\ell}^\top, \qquad R_\ell = \frac{1}{N_{\text{sft}}} \tilde{H}_\ell^{\text{raw}} \Delta Y_\ell^\top$$
   * Solve the **Protected Ridge ($\mathcal{O}_4$) Normal Equation** via `torch.linalg.solve`:
     $$\left(C_{\text{sft},\ell} + \mu \, C_{0,\ell} + \gamma I_{d_{\text{in}}}\right) \Delta W_\ell^\top = R_\ell \quad \Longrightarrow \quad \Delta W_\ell = (\Delta W_\ell^\top)^\top$$
   * *(Optional Low-Rank Regularization Test):* Truncate $\Delta W_\ell$ to top-$r$ SVD components ($r \in \{16, 64, \text{full}\}$) to check if low-rank regularization improves generalization over full-rank ridge.
   * **Commit** $W_\ell \leftarrow W_{0,\ell} + \Delta W_\ell$ before advancing to layer $\ell + 1$!
3. **Apply Circuit 2** (`lm_head` `<|im_end|>` Stop Gate) *last*, using the post-Circuit-3 final-layer states $\tilde{H}_+, \tilde{H}_-$ so the stop gate is perfectly calibrated to the updated residual stream!

---

## A.3 Track 1 Experiments & Baselines (~2 GPU-Hours on `Qwen2.5-3B-Base`)

Compare **6 conditions** on $\mathcal{D}_{\text{chat\_eval}}$ (50 prompts) and $\mathcal{D}_{\text{col}}$ (`WikiText-2`, `MMLU`, `GSM8K`):
1. **`Base-Raw`**: Untouched `Qwen2.5-3B-Base` with bare chat template.
2. **`Base + StopGate Only`** (Circuit 2a vs. Circuit 2b): Isolates how much just adding `<|im_end|>` fixes the model.
3. **`FWSP-SFT (Static Parallel)`**: Circuit 3 computed from stale $W_0$ activations (no cascade refresh) + Circuit 2.
4. **`FWSP-SFT (Bottom-Up Cascade)`**: Full Circuit 1 + Cascade Circuit 3 (`o_proj` only vs. `down_proj` only vs. both) + Circuit 2.
5. **`URIAL-3Shot (Prompt Upper Bound)`**: Frozen `Base` paying +800 prompt tokens on every query.
6. **`LoRA-SFT (Gradient Reference)`**: Standard rank-8 LoRA trained with AdamW/backprop on the *exact same 128 examples* for 3 epochs.

### Track 1 Measurements & Go/No-Go Criteria
* **Metric 1 — Clean `<|im_end|>` Stop Rate (%):** Stops cleanly with `<|im_end|>` and **zero** hallucinated `"User:"`/`"Human:"` turn continuations (`max_new_tokens=512`). *GO Threshold:* **$\ge 80\%$** (vs. Base $\approx 0\%$).
* **Metric 2 — Chat Helpfulness / Format Score:** Automated rubric score (1–5 via a local `Qwen2.5-7B-Instruct` judge or GPT/Claude spot-check + manual inspection of 20 responses). *GO Threshold:* Recovers **$\ge 75\%$** of the gap from `Base-Raw` to `URIAL-3Shot` / `LoRA-SFT`, and **clearly beats `Static Parallel`**.
* **Metric 3 — Pretraining Preservation (Alignment Tax):** `WikiText-2` PPL ratio $\le 1.05\times$, `MMLU` drop $\le 1.5\text{ pp}$, `GSM8K` drop $\le 2.0\text{ pp}$ (expected to beat or match `LoRA-SFT`).
* **Metric 4 — Compile Wall-Clock Time:** Expected **< 2–3 minutes** vs. LoRA-SFT training.

---
---

# Part B: Mathematical Blueprint & Experiment to Verify Whether `Co-FWSP`'s $K \ge 2$ Problems Actually Occur

This part makes **zero assumptions**. It directly measures whether Layer Crowding, Data-Metric Cross-Talk, and Nonlinear Cascade Drift actually break multi-task forward-only composition at $K = 2\dots 6$.

## B.1 Models & $K = 6$ Objectively Scorable Tasks
Run on **two widths** to catch width-dependent capacity effects: **`Qwen3.5-0.8B`** (narrow residual stream, $d=1024$) and **`Qwen2.5-3B-Base`** or **`Qwen3-4B`** ($d=2048\text{–}2560$).

Select **$K = 6$ intermediate-layer tasks** with fast, exact-match scoring (`D_extract=64`, `D_cal=32`, `D_test=150` per task):
* **4 ICL-to-Weights Tasks** (compile 5-shot minus 0-shot target activations at the final prompt token via protected $\mathcal{O}_4$ ridge on `mlp.down_proj` / `o_proj`):
  * $T_1$: **Antonym Generation** (Word $\to$ Antonym)
  * $T_2$: **Country $\to$ Capital**
  * $T_3$: **Sentiment (`SST-2`)** (Review $\to$ Positive/Negative)
  * $T_4$: **EN $\to$ FR Translation** (Word $\to$ French)
* **2 Behavioral Contrast Tasks** (compile whitened mean-difference steering/ablation direction folded into `mlp.down_proj` / `o_proj`):
  * $T_5$: **Sycophancy Resistance** (holding truth against user's false hint)
  * $T_6$: **Concise / JSON Format Adherence** (1-line or strict JSON wrapper)

*(Sanity Gate before running Diagnostics D1–D4: confirm every individual single-task edit achieves $\ge +15\text{ pp}$ gain over $W_0$ on `D_test` at its optimal single layer $\ell_k^*$.)*

---

## B.2 The 4 Direct Failure-Mode Verification Diagnostics (~2 GPU-Hours)

### Diagnostic D1 — Testing Hypothesis 1: *Does Layer Crowding Actually Happen?*
For each task $k \in \{1,\dots,6\}$, sweep every candidate layer $\ell \in \{4, 6, \dots, L-2\}$ independently:
1. Compute the forward-pass **Protected Fisher SNR** at layer $\ell$:
   $$J_{k,\ell} = \Delta\mu_{k,\ell}^\top \left(C_{0,\ell} + \gamma I\right)^{-1} \Delta\mu_{k,\ell}$$
2. Apply the single-layer edit at layer $\ell$ and measure actual held-out gain $G_{k,\ell} = \text{Acc}_k(W_0 + \Delta W_{k,\ell}) - \text{Acc}_k(W_0)$ on `D_cal`.

**Exact Numbers to Record:**
* **Peak Layer Overlap Count:** How many of the 6 tasks land their peak layer $\ell_k^* = \arg\max_\ell G_{k,\ell}$ inside the exact same 3-layer window?
* **Backup Layer Viability ($B_k$):** For each task $k$, count how many layers $\ell \neq \ell_k^*$ retain $G_{k,\ell} \ge 0.85 \, G_{k,\ell_k^*}$. *(If $B_k \ge 3$, Layer Routing has plenty of room to work; if $B_k = 0$, Layer Routing is mathematically impossible!)*
* **SNR-to-Gain Correlation:** Spearman correlation $\rho(J_{k,\ell}, G_{k,\ell})$ across layers $\ell$. *(Tells us whether cheap activation SNR can drive Stage 2, or whether fast causal trial scoring is required.)*

---

### Diagnostic D2 — Testing Hypothesis 2: *Does Naive $K \ge 2$ Composition Actually Fail Due to Cross-Talk?*
Using the verified single-task edits $\{\Delta W_1, \dots, \Delta W_6\}$ (each placed at its greedy peak layer $\ell_k^*$), sweep $K = 1, 2, 3, 4, 5, 6$ (averaged over 3 random task orderings) and measure:

1. **Two Structural Conflict Matrices (logged before merging):**
   * *Euclidean Cosine Overlap:* $C_{ab}^{\text{euc}} = \frac{|\langle \Delta W_a, \Delta W_b \rangle_F|}{\Vert \Delta W_a \Vert_F \Vert \Delta W_b \Vert_F}$
   * *Functional Activation Cross-Talk:* $C_{ab}^{\text{func}} = \frac{\Vert \Delta W_a X_b \Vert_F}{\Vert W_0 X_b \Vert_F}$
2. **Performance Retention Under 4 Progressive Regimes:**
   * **Regime 1 (`Naive Sum`):** $W_0 + \sum_{k=1}^K \Delta W_k$
   * **Regime 2 (`Parallel Independent FWSP`):** Each $\Delta W_k$ individually protects $\mathcal{D}_0$ via $C_{0,\ell}$, then summed.
   * **Regime 3 (`Shared-Layer Orthogonalization — No Routing`):** Keep all tasks at their greedy peak layers $\ell_k^*$, and resolve shared layers via **both** (a) **F-TSV Data-Metric SVD** (`arXiv:2611.35082`), (b) **Continuous Multi-Task Ridge** $\left(\sum_k \Delta W_k C_{k,\ell}\right)\left(\sum_k C_{k,\ell} + \mu C_{0,\ell}\right)^{-1}$, and (c) **Discrete Joint Null-Space Projector** $(I - U_{\text{prot}} U_{\text{prot}}^\top)$ where $U_{\text{prot}} = \text{SVD}_{\text{top}}([U_{0,\ell}, \{U_{a,\ell}\}_{a \neq k}])$.
   * **Regime 4 (`Stage-2 Layer-Routed`):** Route tasks to distinct high-viability layers ($\ell_k \neq \ell_{k'}$) using `scipy.optimize.milp` on the D1 utility matrix, then sum/orthogonalize.

**Exact Numbers to Record:**
* **Mean Oracle Retention Ratio:** $R(K) = \frac{1}{K}\sum_{k=1}^K \frac{\text{Gain}_k^{\text{composed}}}{\text{Gain}_k^{\text{single}}}$
* **Worst-Task Retention:** $R_{\min}(K) = \min_{k \le K} \frac{\text{Gain}_k^{\text{composed}}}{\text{Gain}_k^{\text{single}}}$
* **Collateral Damage:** `WikiText-2` PPL ratio $\text{PPL}/\text{PPL}_0$.

---

### Diagnostic D3 — Testing Hypothesis 3: *How Large Is Nonlinear Cascade Drift Across Layers?*
Select two tasks placed at separated depths $\ell_1 < \ell_2$ (e.g., $\ell_1 = 10,\; \ell_2 = 20$), **AND** simultaneously log the exact same metrics across layers $\ell \in \{8\dots 28\}$ of **Track 1’s URIAL-to-Weights SFT**!

After committing $W^{(1)} = W_0 + \Delta W_{\ell_1}$, compute three exact geometric drift diagnostics at downstream layer $\ell_2$:
1. **Relative Activation Shift:**
   $$\delta_{\text{act}}(\ell_2) = \frac{\Vert \tilde{X}_{\ell_2} - X_{\ell_2} \Vert_F}{\Vert X_{\ell_2} \Vert_F}$$
2. **Task Subspace Rotation (Principal Angle):**
   $$\theta_{\text{rot}}(\ell_2) = \arccos\!\left(\frac{|\langle u_{k,\ell_2},\, \tilde{u}_{k,\ell_2} \rangle|}{\Vert u_{k,\ell_2} \Vert_2 \Vert \tilde{u}_{k,\ell_2} \Vert_2}\right) \quad \text{(in degrees)}$$
3. **Covariance Drift:**
   $$\delta_{C}(\ell_2) = \frac{\Vert \tilde{C}_{0,\ell_2} - C_{0,\ell_2} \Vert_F}{\Vert C_{0,\ell_2} \Vert_F}$$

Then compare **Static Parallel** ($\Delta W_{\ell_2}$ fit using stale $X_{\ell_2}, C_{0,\ell_2}$) vs. **Bottom-Up Cascade** ($\Delta W_{\ell_2}$ fit using refreshed $\tilde{X}_{\ell_2}, \tilde{C}_{0,\ell_2}$) directly on held-out `D_test` accuracy and PPL!

---

# Part C: The Objective Go / No-Go Decision Matrix

After running this single ~4 GPU-hour Kaggle diagnostic suite, read off your numbers against this table—**zero guesswork, zero sunk-cost bias**:

| Observed Diagnostic Result | Interpretation | Exact Paper Direction to Commit To |
| :--- | :--- | :--- |
| **Track 1 PASS** (Stop Rate $\ge 80\%$, Chat $\ge 75\%$ of URIAL/LoRA, PPL $\le 1.05\times$) **AND** Cascade beats Static SFT ($\delta_{\text{act}} > 10\%$ & clear quality win) **AND** Track 2 shows real $K \ge 2$ failure ($R_{\min} < 75\%$ for Naive/Parallel FWSP) | **Best-Case Jackpot!** Both Backprop-Free SFT and Cascade Multi-Circuit Composition are empirically verified! | **Flagship Paper:** *"Compositional Forward Weight-Space Compilation: Backprop-Free Superficial SFT & Multi-Task Circuit Linking"* — unified theory + SFT + $K$-scaling laws! |
| **Track 1 PASS** (Clean `Base -> Chat` SFT in <3 min with zero forgetting), **BUT Track 2 shows Naive $K=6$ summing already retains $>93\%$** | Generic $K=6$ task collision is mild at 3B/4B width, **whereas** multi-layer `Base -> Chat` compilation is huge and undeniably useful! | **Kill generic Co-FWSP collision claims.** Go 100% into **Backprop-Free Superficial SFT (`Base -> Chat`)**: test across 4 base models, `<think>` mode compilation, multi-turn limits (`W_Q, W_K` analysis), and `LoRA-SFT` forgetting comparisons! |
| **Track 1 FAILS** (e.g., URIAL-to-Weights breaks down during 150-token decoding due to attention routing), **BUT Track 2 PASSES** (Naive/Parallel FWSP drops $<75\%$ retention at $K=4\text{–}6$, while Layer Allocation + Cascade recovers $>90\%$) | Full autoregressive SFT exceeds linear write-matrix editing, while multi-task FWSP composition is a real, solved bottleneck! | Commit cleanly to **`Co-FWSP`** (Phase B: E1–E6) and include the SFT failure as a crisp **Representational / Attention-Routing Boundary** section! |
| **BOTH Track 1 FAIL and Track 2 shows NO collision** | Forward-only SFT fails *and* naive multi-task FWSP already works effortlessly. | **Abort & Pivot immediately** after only 4 GPU-hours—you avoided a dead-end paper! |

---

### Execution Plan for This Diagnostic Suite (2 Tiny Kaggle Notebooks, ~4 GPU-Hrs Total)
1. **`diag_1_fwsp_sft.ipynb` (~2 GPU-hrs on `Qwen2.5-3B-Base`):**
   * Runs Circuit 1 (token anchoring) + Circuit 2a vs. 2b (`<|im_end|>` FisherGate vs. Margin-Targeted Ridge) + Circuit 3 (`Static` vs. `Cascade` URIAL-to-Weights on `o_proj` / `down_proj`) + `LoRA-SFT` baseline on the same 128 examples + logs Cascade Drift ($\delta_{\text{act}}, \delta_C$).
2. **`diag_2_cofwsp_verify.ipynb` (~2 GPU-hrs on `Qwen3.5-0.8B` & `Qwen2.5-3B-Base`):**
   * Runs Diagnostics **D1** (Layer crowding + SNR vs. causal gain), **D2** ($K=1 \to 6$ retention across Naive, Parallel FWSP, F-TSV/Ridge/Joint-Null, and Layer-Routed), and **D3** (2-layer cascade activation & subspace rotation).