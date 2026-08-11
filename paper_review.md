# NeurIPS Reject-Risk Review — HadamardQuant (May 2026)

Scope: Review of the draft in `hadamard_paper.tex` + appendix `hadamard_proofs.tex`.

## Prerequisite checklist (currently NOT satisfied)

- **Claims anchored to evidence:** ❌ Several numeric tables/claims appear not tied to recorded experiments in this repo.
- **Figures finalized:** ❌ No figures; only tables.
- **All sections drafted:** ⚠️ Draft is missing an Abstract (required for NeurIPS) and does not include algorithm pseudocode (reviewers will ask for it).
- **Limitations present:** ✅ Present and reasonably honest.
- **No TODO markers:** ✅ None seen.

Given the above, the review below is written in “adversarial / reject-first” mode, focusing on acceptance blockers.

---

## Reject-first simulation (one-paragraph reject summary)

This paper proposes replacing TurboQuant’s dense random rotation with a randomized Hadamard-based structured rotation to reduce compute/memory. However, the core theoretical guarantee is conditional on an unproven “codebook transfer stability” assumption, weakening the claimed near-optimality. The experimental section contains many precise numerical claims (MSE tables, KS p-values, seed variance, dimension thresholds) without a clearly reproducible pipeline and includes at least one validation experiment that is tautological under the stated data distribution. The novelty relative to existing structured transforms (SRHT/Fastfood/QuaRot/QuIP-like pipelines) is not sharply isolated, and the evaluation does not convincingly demonstrate end-to-end impact on realistic LLM/ANN workloads or actual GPU latency.

---

## Top acceptance blockers (fix these first)

### 1) **Unsupported / likely-placeholder experimental numbers (fatal trust issue)**
Symptoms in `hadamard_paper.tex`:
- Hard-coded **MSE table** with exact values and a global claim “gap < 0.2%”.
- Hard-coded **KS table** with **p-values** (method for p-value not specified and not derived in code here).
- Hard-coded **inner-product table**.
- “Dimension threshold” section reports numeric thresholds.

Why this blocks NeurIPS:
- Reviewers will not tolerate “looks fabricated” results; it can trigger rejection for lack of scientific integrity.

Fix:
- Until runs are produced and logged, **remove or clearly mark as preliminary** (and don’t include p-values unless you compute them correctly).
- Tie every table row to an actual run artifact (config + seed + commit/hash + script version) and reference it.

### 2) **Coordinate-distribution validation is currently non-informative (can get called out quickly)**
You currently validate “Hadamard coordinates follow Beta” using **random unit vectors**.
- If \(\x \sim \mathrm{Unif}(\mathbb{S}^{d-1})\), then for any fixed orthogonal \(\Pi\), \(\Pi\x\) is also uniform, so the coordinate law is Beta *regardless of rotation*. This makes the experiment a tautology.

Fix:
- Replace with a stress-test family (e.g., \(\x=e_1\), k-sparse, Hadamard-aligned) where the structured rotation randomness matters.
- Report KS vs Normal for \(\sqrt{d}\,y_j\) and show the D3 ablation effect.

### 3) **Theory is conditional on an unproven transfer assumption (major theoretical weakness)**
Appendix `hadamard_proofs.tex` explicitly assumes “codebook transfer stability” to convert KS/CDF closeness into quantization-cost closeness.

Why this blocks NeurIPS:
- The main novelty claim is “near-optimal distortion-rate guarantees.” If the key step is assumed, reviewers may consider the guarantee incomplete.

Fix options:
- (Best) Prove a distributional stability bound for the 1D k-means objective under a metric you can control (e.g., Wasserstein/TV/KS with additional regularity).
- (Practical) Keep the assumption, but (i) weaken wording (“conditional guarantee”), and (ii) add a **strong empirical validation** showing the transfer gap decays with d and is small across b.

### 4) **Novelty narrative is not yet sharp enough (risk: “obvious SRHT trick”)**
The use of RHT/SRHT is classic; many quantization papers already use Hadamard mixing.

Fix:
- Explicitly state what is new:
  - Why **two Hadamards + an input sign preconditioner (D3)** is necessary for worst-case vectors (not just a standard RHT).
  - The exact theorem you can prove *without* learning or data dependence.
  - Any new insight about codebook transfer / residual dependence.

### 5) **Evaluation does not yet match the motivation (LLM KV caches / ANN) (major)**
The intro motivates KV caches and ANN, but the experiments focus on synthetic unit-sphere vectors.

Fix:
- Add at least one realistic downstream task:
  - ANN recall@k on embeddings, or
  - KV-cache “needle” retrieval / long-context perplexity proxy,
  - plus GPU runtime/latency comparisons.

---

## Writing + reproducibility issues reviewers will flag

- **Missing Abstract** (required for NeurIPS).
- **Algorithm description/pseudocode**: the method section is mostly proofs; reviewers want a clear algorithm box describing encoding/decoding, storage format, and how randomness is seeded.
- **Compute/storage accounting**: storage table should match the actual rotation definition (D1,H,D2,H,D3 implies **3d bits**, not 2d bits). Also clarify whether you bit-pack or store int8 on GPU.
- **Table style**: you use vertical rules in tables while also using booktabs; NeurIPS reviewers expect booktabs-only style.

---

## Figure/table checklist (what’s missing)

NeurIPS-friendly minimal set:
1) **Method diagram**: input \(\x\) → (signs + Hadamards) → scalar quantization → reconstruction, and where seeds/storage live.
2) **Main performance plot**: MSE gap vs d (log scale), multiple b, with error bars over seeds.
3) **Critical ablation plot**: D3 on/off for structured inputs (e1/k-sparse) showing KS vs Normal and MSE degradation without D3.
4) **Runtime plot**: CPU + GPU (if possible) rotation time vs d.

---

## One concrete “delete an unsupported strong claim” recommendation

Delete or soften: “Comprehensive experiments… downstream tasks” in the contributions list until you actually have downstream results.

---

## Quick patch suggestions (low effort, high trust)

- Replace “validate all theoretical bounds” with “validate key predictions (gap scaling, D3 necessity, transfer gap)”.
- Add a short “Reproducibility” paragraph: seeds, #vectors, calibration/test split, how codebooks are built.
- Add an explicit “What we prove vs what we assume” box.

