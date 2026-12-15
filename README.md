# Generative Product Retrieval via RQ-VAE Semantic IDs & Trie-Constrained Beam Decoding

[![Live Interactive Demo](https://img.shields.io/badge/Live_Interactive_Demo-evanmill.cv-1D4ED8?style=flat-square)](https://evanmill.cv/?project=gen-se)
[![Stack](https://img.shields.io/badge/PyTorch-Qwen2.5--1.5B_%7C_SigLIP2_%7C_RQ--VAE-0F172A?style=flat-square)](./pyproject.toml)

End-to-end 8-stage generative retrieval framework over **Amazon Reviews 2023 (Industrial & Scientific, 25,847 items, 412,938 interactions)**. Combines **SigLIP2 per-dimension residual-gated multimodal fusion**, **three-layer RQ-VAE with Sinkhorn-Knopp zero-collision Semantic ID assignment**, **Qwen2.5-1.5B atomic SID vocabulary expansion (`+770` tokens) with two-stage warm-up SFT**, and **prefix-trie constrained beam search** (`FastAPI` serving).

- **Interactive Codebook & Prefix-Trie Visualizer**: [`https://evanmill.cv/?project=gen-se`](https://evanmill.cv/?project=gen-se)

![System Overview](docs/figures/fig01_system_overview.svg)

---

## Measured Pipeline Highlights

| Stage | Module (`src/genrec/`) | Key Empirical Finding |
| :--- | :--- | :--- |
| **1–2. Multimodal Extraction** | `genrec.data`, `genrec.features` | `50,985` users, `25,847` items, `259,983` next-item training sequences; SigLIP2 paired image + title/attribute embeddings. |
| **3. Residual Gated Fusion** | `genrec.fusion` | Per-dimension residual gating lifts dense validation recall over raw text (`6.2%` -> `12.8%` trained text -> `13.1%` mean fusion -> `13.8%` scalar gate -> **`14.2%` per-dim gate**). |
| **4. Zero-Collision RQ-VAE** | `genrec.sid` | Raw 3-layer quantization produces `1,269` colliding groups (`2,871` items); Sinkhorn optimal transport + `55` disambiguation tokens achieve **`0` collisions across all `25,847` items**. |
| **5–7. Two-Stage SFT & Trie Beam** | `genrec.sft`, `genrec.infer` | Embedding warm-up + full-parameter SFT on `Qwen2.5-1.5B` (`+770` SID tokens) prevents codebook prediction collapse (`1.03% -> 11.45%` val HR@50) and decodes `50` guaranteed-valid items via prefix-trie beam search (`10.15%` test HR@50). |
| **8. Online Serving** | `genrec.serve` | FastAPI synchronous, asynchronous, and batch candidate generation endpoints with deterministic CPU smoke verification (`scripts/smoke_e2e.sh`). |

---

## Reproducible Stage Execution

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python -e .

# Run deterministic end-to-end smoke test (synthetic catalog, full train -> RQ-VAE -> Trie decode -> FastAPI check)
bash scripts/smoke_e2e.sh

# Full 8-stage pipeline
scripts/01_data.sh
scripts/02_features.sh
scripts/03_fusion.sh
scripts/04_sid.sh
scripts/05_sft_data.sh
scripts/06_sft_train.sh
scripts/07_infer.sh
scripts/08_serve.sh
```
