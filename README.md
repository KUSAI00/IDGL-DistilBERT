# IDGL + DistilBERT for Sentiment Regression

*Extending Iterative Deep Graph Learning with a transformer encoder for movie-review sentiment regression.*

> MSc Project — Università di Bologna · Dec 2025 – Feb 2026

This project takes the [Iterative Deep Graph Learning (IDGL)](https://github.com/hugochan/IDGL)
framework from NeurIPS 2020 and swaps out its original **GloVe + BiLSTM** text encoder for
**DistilBERT**. The transformer is fine-tuned jointly with a differentiable graph learner, so the
sentence graph and the word representations are optimised together rather than in isolation.

The task is **sentiment regression** on the Movie Review Dataset (MRD): predict a continuous
sentiment score from review text, scored with R² (explained variance).

<p align="center">
  <img src="all_out/visualization/mrd_anchor_frozen_bert_full_F_gcn_p4/sample_2_graph.png" width="80%" alt="Learned word graph for a sample review">
</p>

<p align="center">
  <em>A graph the model learned for a single review. Each node is a DistilBERT subword token;
  edges are the connections the graph learner decided were worth keeping.</em>
</p>

---

## What's different from the original IDGL

| | Original IDGL | This project |
|---|---|---|
| Text encoder | GloVe + BiLSTM | DistilBERT (frozen *or* fine-tuned) |
| Task | Node classification | Sentiment **regression** (R²) |
| Encoder training | Fixed embeddings | Joint fine-tuning with a separate LR |
| Graph learner | Multi-head weighted cosine | Same, kept and tuned for subword tokens |
| Propagation | GCN / GAT | GCN / GAT (both evaluated) |

Everything else — the iterative graph refinement loop, the anchor approximation for linear-complexity
graph learning, and the graph regularisation losses — is inherited from IDGL.

---

## How it works

1. **Encode.** A review is tokenised and passed through DistilBERT to get contextual token embeddings.
2. **Learn a graph.** A multi-head weighted-cosine metric builds a soft adjacency over the tokens
   (kNN-sparsified). This is the *graph learner* — it's differentiable, so it trains end to end.
3. **Propagate.** A GCN or GAT spreads information across the learned graph.
4. **Iterate.** Steps 2–3 repeat for a few rounds; the graph and embeddings refine each other.
5. **Regress.** A pooled representation is mapped to a single sentiment score.

The **anchor** variant approximates the full token-by-token graph with a smaller set of anchor nodes,
dropping the cost from quadratic to roughly linear in sequence length.

<p align="center">
  <img src="images/arch.png" width="70%" alt="IDGL architecture">
</p>

The attention-style adjacency the learner produces is interpretable. The heatmap below is the
node-to-node graph for the same review shown above — you can read off which tokens the model tied
together:

<p align="center">
  <img src="all_out/visualization/mrd_anchor_frozen_bert_full_F_gcn_p4/sample_2_heatmap.png" width="70%" alt="Learned node-node adjacency heatmap">
</p>

---

## Results

Test-set R² on MRD. All graph models use the multi-head cosine learner with 4 heads and a
64-dim hidden size.

| Encoder | IDGL variant | GNN | Test R² |
|---|---|---|:---:|
| DistilBERT, MLP head (no graph) | — | — | ~0.42 |
| DistilBERT, **frozen** | Anchor | GCN | 0.528 |
| DistilBERT, **frozen** | Anchor | GAT | **0.578** |
| DistilBERT, **fine-tuned** | Full IDGL | GCN | 0.684 |
| DistilBERT, **fine-tuned** | Anchor | GCN | **0.686** |

Three things stand out:

- **Joint fine-tuning more than doubles explained variance** over DistilBERT alone — R² climbs from
  roughly 0.42 to **0.686**.
- **The anchor (linear) model matches full quadratic IDGL** — 0.686 vs 0.684 — so the cheaper graph
  approximation costs essentially nothing in accuracy here.
- **With a frozen encoder, GAT beats GCN** (0.578 vs 0.528). Attention-based propagation makes better
  use of fixed representations.

---

## Repository layout

```
.
├── src/
│   ├── main.py                     # entry point: train / evaluate
│   ├── visualize_mrd_graphs.py     # render learned graphs + adjacency heatmaps
│   ├── config/mrd/                 # experiment configs (the .yml files)
│   └── core/
│       ├── model.py, model_handler.py
│       ├── layers/                 # gnn.py (GCN/GAT), graphlearn.py (graph learner)
│       ├── models/text_graph.py    # the TextGraphRegression model
│       └── utils/bert_utils.py     # DistilBERT tokenizer + embedding wrappers
├── data/mrd/                       # Movie Review Dataset
├── all_out/                        # saved runs, metrics, and visualizations
└── images/                         # architecture figure
```

---

## Getting started

Python 3.10 is recommended. Use a virtual environment.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Key dependencies: `torch`, `dgl`, `transformers`, `accelerate`, `scikit-learn`, `networkx`, `nltk`.

### Train / evaluate

From the `src/` folder:

```bash
python main.py -config config/mrd/idgl_anchor_bert_optimized.yml
```

Outputs (metrics, predictions, saved params) land in the `out_dir` set in the config.

### Visualize the learned graphs

```bash
python visualize_mrd_graphs.py -config config/mrd/idgl_anchor_bert_optimized.yml
```

This writes per-sample graph plots and adjacency heatmaps like the ones above.

### Config knobs worth knowing

The `.yml` config controls the whole experiment. The switches that matter most:

| Setting | What it does |
|---|---|
| `use_distilbert` | Use DistilBERT as the encoder |
| `fix_vocab_embed` | `False` = fine-tune the encoder, `True` = freeze it |
| `graph_module` | `gcn` or `gat` |
| `graph_metric_type` | Graph learner — `weighted_cosine`, `attention`, `kernel`, … |
| `graph_learn_num_pers` | Number of metric heads (4 here) |
| `bert_learning_rate` | Separate, smaller LR for the transformer |
| `max_iter` | Graph-refinement iterations (set `0` to disable the loop) |

---

## Acknowledgements & license

This work builds directly on **IDGL** by Yu Chen, Lingfei Wu, and Mohammed J. Zaki.
The original code is at [hugochan/IDGL](https://github.com/hugochan/IDGL) and is released under the
**Apache License 2.0**, which this repository retains (see [`LICENSE`](LICENSE)). The DistilBERT
encoder and tokenizer come from Hugging Face [`transformers`](https://github.com/huggingface/transformers).

If you use the underlying framework, please cite the original paper:

```bibtex
@article{chen2020iterative,
  title={Iterative Deep Graph Learning for Graph Neural Networks: Better and Robust Node Embeddings},
  author={Chen, Yu and Wu, Lingfei and Zaki, Mohammed},
  journal={Advances in Neural Information Processing Systems},
  volume={33},
  year={2020}
}
```
