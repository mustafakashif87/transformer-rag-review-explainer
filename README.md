# Transformer RAG Review Explainer

A three-stage pipeline built from scratch in PyTorch: a Transformer encoder classifies an Amazon review, a retrieval step finds similar reviews by embedding similarity, and a GPT-style decoder writes a one-sentence explanation conditioned on both.

No pretrained models, HuggingFace or FAISS: attention, positional encoding, causal masking, retrieval and greedy decoding are all implemented by hand.

```
"Battery died after one week..."
        │
        ▼
  Encoder      →  sentiment: Negative · length: Short · 128-d CLS embedding
        │
        ▼
  Retrieval    →  top-3 most similar training reviews (cosine similarity)
        │
        ▼
  Decoder      →  "this review is negative because the reviewer ... in a short review"
```

## Data

36,000 reviews from the Amazon 5-core datasets: 12,000 each from Beauty, Cell Phones & Accessories, and Sports & Outdoors. Split 70/15/15 (25,200 / 5,400 / 5,400), stratified by sentiment.

- **Sentiment:** 1–2 stars → Negative, 3 → Neutral, 4–5 → Positive. The data is heavily skewed: 80% of reviews are Positive.
- **Length bucket:** Short / Medium / Long, split at the training-set word-count tertiles (≤37, ≤84, >84 words).
- **Vocabulary:** 19,872 tokens, built from the training split only.

## Architecture

| Part | Model | Details |
|---|---|---|
| A. Encoder | Encoder-only Transformer, 2.8M params | d_model 128, 4 heads, 2 layers, FFN 256, Pre-LayerNorm, sinusoidal positions, CLS pooling. Two heads trained jointly: `L = 1.0·L_sentiment + 0.5·L_length` |
| B. Retrieval | Cosine similarity | All 25,200 training CLS embeddings normalised once into a matrix; each query is a single matrix multiply. k = 3 |
| C. Decoder | GPT-style causal Transformer, 5.4M params | Prompt `[REVIEW] … [SENTIMENT] … [FEATURE] … [CONTEXT] … [EXPLANATION]`; loss masked to explanation tokens only; greedy decoding |

Training uses AdamW with linear warmup (200 steps) and cosine decay, 8 epochs per model.

## Results (test set, 5,400 reviews)

**Encoder**

| Task | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Sentiment | 0.817 | 0.49 | 0.78 |
| Length bucket | 0.991 | 0.99 | 0.99 |

Per-class sentiment F1: Positive 0.91, Negative 0.42, Neutral 0.15. The class imbalance pulls the model towards Positive; Neutral (3-star) reviews are both rare and genuinely ambiguous.

**Decoder ablation:** a second decoder was trained separately without the retrieved context.

| System | Test perplexity |
|---|---|
| With retrieval (k = 3) | 1.0009 |
| Without retrieval | 1.0007 |

Retrieval did **not** help. The target explanations follow a fixed template built from the sentiment and length labels, so both decoders learn them almost perfectly (perplexity ≈ 1.0) and the retrieved reviews carry no extra signal. Free-form explanation targets would be needed to measure what retrieval adds.

## Limitations and next steps

- **Class imbalance:** weighted loss or resampling would likely raise Negative and Neutral recall.
- **Templated explanations:** the decoder learns a template rather than real reasoning, which is also why the ablation shows no difference.
- **Retrieval quality:** similarity scores are uniformly high (≈0.98) and retrieved reviews often disagree with the query's sentiment, so the embedding space is not well separated.

## Repository

```
├── review_rag_explainer.ipynb      # full pipeline; run top to bottom
├── models/
│   ├── encoder.pt
│   └── decoder.pt
└── results/
    ├── eval_metrics.json           # test metrics reported above
    └── vocab.pkl
```

The notebook also writes `results/train_embeddings.pkl` and `models/decoder_baseline.pt`. They are not committed and are regenerated on each run.

## Running it

Requires Python 3.10+, PyTorch 2.x, NumPy, pandas, scikit-learn, matplotlib and tqdm. It was run on a Kaggle GPU.

1. Download the Amazon 5-core review files for Beauty, Cell Phones & Accessories, and Sports & Outdoors.
2. Set `CONFIG["data_dir"]` and `CONFIG["category_files"]` in the first code cell to their location.
3. Run all cells in order.

---

Built for CS-4063 Natural Language Processing, FAST-NUCES.
