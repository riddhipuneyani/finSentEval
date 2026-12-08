# FinSentEval

A controlled evaluation framework for quantifying the value of domain-adaptive pre-training (FinBERT vs. BERT and other general-purpose encoders) in financial sentiment analysis.

This repository contains the full experimental pipeline used to produce every result reported in *"FinSentEval: A Controlled Evaluation Framework for Quantifying the Value of Domain-Adaptive Pre-training in Financial Sentiment Analysis."*

## What this is

FinSentEval fixes data splits, fine-tuning hyperparameters, and random seeds across model conditions so that the pre-trained checkpoint is the only thing that varies. It is used here to run two experiment sets:

- **E1 (breadth):** six model conditions (BERT, RoBERTa, DistilBERT, FinBERT, and two TF–IDF classical baselines) on Financial PhraseBank (75% agreement subset), five seeds each.
- **E2 (depth):** a leakage-controlled triad of FinBERT checkpoints with different, known exposure histories (FinBERT-pretrain, FinBERT-Prosus, FinBERT-tone) plus BERT, evaluated across three datasets (PhraseBank 75%, PhraseBank 100%, FiQA 2018 Task 1) with full cross-dataset generalisation testing.

The central finding: on PhraseBank 75% — the benchmark most commonly used to demonstrate FinBERT's superiority — the domain-adaptation effect is close to zero, and the measured advantage is attributable almost entirely to the checkpoint's prior exposure to that exact benchmark. On FiQA, a benchmark none of the checkpoints had seen, domain adaptation produces a genuine, substantial improvement.

## Repository contents

| File | Description |
|---|---|
| `FinSentEval_v3.ipynb` | Final notebook: full E1 + E2 pipeline, leakage decomposition, cross-dataset generalisation, expanded error taxonomy. Reproduces every number in the paper. |
| `legacy/FinSentEval.ipynb` | v1: original BERT-vs-FinBERT-Prosus comparison on PhraseBank 75% only. |
| `legacy/FinSentEval_v2.ipynb` | v2: adds RoBERTa, DistilBERT, and classical baselines (the E1 grid). |
| `requirements.txt` | Pinned dependency versions. |

## Running it

Designed for Google Colab with a free-tier T4 GPU.

1. Open `FinSentEval_v3.ipynb` in Colab.
2. Run all cells top to bottom. The install cell pins `datasets==2.20.0` (later versions dropped support for the legacy PhraseBank loading script) and the `Trainer` call auto-detects whether your `transformers` version expects `tokenizer=` or `processing_class=`.
3. Full run (60 fine-tuning runs, 180 test-set evaluations) takes roughly 60–90 minutes on a T4.
4. Outputs: per-seed prediction files, aggregated results tables (in-domain, cross-dataset, leakage decomposition, error taxonomy), and the three figures used in the paper (`fig_multidataset_comparison.png`, `fig_seed_boxplots.png`, `fig_error_taxonomy.png`).
5. - `FinSentEval_v4.ipynb` - Colab notebook (GPU) that runs all experiments; results are saved to results_v4.csv.
6.- `analyze_v4.py` - statistics and tables: `python analyze_v4.py --results revision1/data/results_v4.csv --legacy revision1/data/all_metrics.csv --overlap revision1/data/overlap_report.json --annot revision1/data/annotation_sheet_AUTHOR.csv --out v4_out`
7.- `revision1/data/` - per-run results (10 seeds), overlap report, validation annotations.

## Reproducibility

- Seeds: 13, 42, 123, 2024, 31337
- Split: 80/10/10 stratified, split seed 7 (identical across all model conditions and datasets)
- Fine-tuning: AdamW, lr 2e-5 linear decay + 10% warmup, batch size 16, max length 128, 4 epochs, fp16, checkpoint selection by best validation macro-F1
- Classification heads are re-initialised for every checkpoint before fine-tuning, so no condition starts with a task-specific advantage

Full specification in Table I of the paper.

## Datasets

Not redistributed here — obtained from their canonical public sources at runtime:

- Financial PhraseBank ([Malo et al., 2014](https://www.researchgate.net/publication/251231364_Good_Debt_or_Bad_Debt_Detecting_Semantic_Orientations_in_Economic_Texts))
- FiQA 2018 Task 1 ([Maia et al., 2018](https://sites.google.com/view/fiqa/))

## Citation

If you use this framework, please cite the accompanying paper (see repository for full reference once published).

## License

MIT (or your preferred license — add a `LICENSE` file to the repo).
