# TF-JST: Cold-Start Aspect & Temporal Sentiment Engine

A Rust implementation of **Temporal Fuzzy Joint Sentiment-Topic (TF-JST)** modeling for cold-start aspect-based sentiment analysis on sparse e-commerce product reviews, paired with an Axum web server for sub-millisecond live fold-in inference.

## Overview

Standard bag-of-words topic models struggle on cold-start product reviews due to short document lengths, mixed contrastive clauses, negation flips, and out-of-vocabulary typos. TF-JST addresses these failure modes from probabilistic first principles:

- **Collapsed Gibbs Sampling with Asymmetric Dirichlet Priors:** Jointly infers latent aspect distributions ($\alpha_k$) and sentiment polarities ($\gamma_l$) updated via Minka's fixed-point iteration, with exponentially decayed temporal priors across historical review epochs ($T = 6$).
- **Contrastive Clause Segmentation & Compositional Negation:** Splits sentences at contrastive pivots (`but`, `however`, `though`, `although`, `yet`, `whereas`, `until`) and applies a 2-token negation window (`not_<stem>`) with double-negative resolution.
- **Fuzzy Orthographic Membership ($\mu_{\tilde{V}}$):** Maps misspelled or noisy tokens (`batery`, `disapointing`, `fualty`) onto canonical vocabulary terms using Damerau-Levenshtein edit distance with Gaussian-weighted $\alpha$-cut pruning.
- **Metadata Decontamination:** Filters product metadata (`meta_electronics_2023.jsonl`) to remove accessory bleed (cases, folios, sleeves, mounts, cables) before training subcategory checkpoints.
- **Sub-Millisecond Fold-In Inference:** Serves frozen `.bin` checkpoints over an Axum REST API (`/api/infer`, `/api/categories`) with a dark-mode split-view diagnostic UI.

## Trained Subcategory Checkpoints

| Subcategory | Checkpoint | Aspects ($K$) | Epochs ($T$) | Vocabulary ($V$) |
| :--- | :--- | :---: | :---: | :---: |
| Electronics (General) | `models/electronics_all.bin` | 6 | 6 | 6,500 |
| Cameras & Optics | `models/cameras.bin` | 6 | 6 | 2,027 |
| Headphones & Audio | `models/headphones.bin` | 6 | 6 | 1,479 |
| Keyboards & Peripherals | `models/keyboards.bin` | 6 | 6 | 665 |
| Monitors & Displays | `models/monitors.bin` | 6 | 6 | 582 |

## Project Structure

```text
├── src/
│   ├── main.rs         # CLI entrypoint (train-jsonl, audit, train-demo, serve) & Axum HTTP routes
│   ├── model.rs        # TF-JST Collapsed Gibbs sampler, Minka updates, fuzzy lookup & fold-in inference
│   └── preprocess.rs   # Contrastive clause splitter, negation windowing, stemming & vocabulary builder
├── static/
│   └── index.html      # Dark-mode diagnostic UI for live cold-start review evaluation
├── models/             # Serialized bincode (.bin) subcategory checkpoints
└── Cargo.toml

quit
exit
