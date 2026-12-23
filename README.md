# LoRA adaptation of VisionLLMv2 for PPE and incident detection

Master 2 research, ENSPY, University of Yaoundé I. Author: Flora Pansy Nkwenti. Supervisor: Pr Bernabé Batchakui.

## Problem

Can one vision-language model, with a small adapter per task, handle surveillance tasks that usually need separate detection models?

- **PPE compliance:** `compliant` or `non_compliant`
- **Incident detection:** `fire_explosion`, `weapon_visible`, `person_down` or `normal`

## Method

- Base model: [VisionLLMv2](https://github.com/OpenGVLab/VisionLLM)
- One LoRA adapter per task (rank 16, alpha 32, on `q_proj` and `v_proj`; 0.14% of parameters trained)
- Baseline: the same model without an adapter (called "zero-shot"; "few-shot" in the code means LoRA-adapted)

## Data splits

| Task | Training | Test |
|---|---|---|
| PPE | 868 | 218 |
| Incident detection | 942 | 236 |

Random 80/20 split with seed 42.

## Results

| Evaluation | Baseline | LoRA-adapted |
|---|---|---|
| PPE accuracy, held-out (218 images) | 31.65% | 81.65% |
| PPE output format compliance | 63.76% | 100% |
| Incident accuracy, in-domain | not reported here | 98.73% |
| Incident accuracy, out-of-domain (160 images) | 53.12% | 81.25% |

The out-of-domain set comes from other sources (Simuletic synthetic CCTV and RLVS).

### External test on SH17 (1,515 images, LoRA only)

| Class | Precision | Recall | Images |
|---|---|---|---|
| compliant | 0.182 | 1.000 | 16 |
| non_compliant | 1.000 | 0.952 | 1,499 |

The classes are very imbalanced, so accuracy alone is misleading: 72 non-compliant images were labelled compliant.

## Evaluation pitfalls found and fixed

- Data leakage had inflated PPE accuracy to 99.36%.
- The SH17 class indices did not match those first assumed.
- The adapter had contaminated the zero-shot baseline.

## Cost to general ability (incident adapter)

| Benchmark | Baseline | With adapter |
|---|---|---|
| POPE accuracy | 88.80% | 83.27% |
| MME Perception | 1503.6 | 1400.0 |

## Limitations

- The split is random by filename; near-duplicate images across training and test sets have not been ruled out here.
- There is no separate validation set in the split.
- The SH17 test has only 16 compliant images.

## Running the notebook

`VisionLLMv2_LoRA_evaluation.ipynb` was written for Google Colab with a GPU. Datasets, model weights and adapters are not included.
