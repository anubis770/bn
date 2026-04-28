# Recommended Training Datasets

## Pretraining Data Mix (Reasoning-First)

| Category | Dataset | HuggingFace | Tokens | Mix % | License |
|---|---|---|---|---|---|
| Code | The Stack v2 (dedup) | [bigcode/the-stack-v2-dedup](https://huggingface.co/datasets/bigcode/the-stack-v2-dedup) | 900B+ | 30% | Permissive |
| Code (edu) | Stack-Edu | [HuggingFaceTB/stack-edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) | ~15B | 10% | Apache 2.0 |
| Math | MegaMath | [MegaMath/MegaMath](https://huggingface.co/datasets/MegaMath/MegaMath) | 370B | 10% | Open |
| Math | Nemotron-CC-Math | [nvidia/Nemotron-CC-Math](https://huggingface.co/datasets/nvidia/Nemotron-CC-Math) | 133B | 5% | CC-BY-4.0 |
| Science/Edu | FineWeb-Edu (score ≥ 3) | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 1.3T | 20% | Apache 2.0 |
| Synthetic | Cosmopedia v2 | [HuggingFaceTB/cosmopedia-v2](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-v2) | 28B | 10% | Apache 2.0 |
| General Web | DCLM-Baseline | [mlfoundations/dclm-baseline-1.0](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | 2.5T | 10% | Open |
| Proofs | Proof-Pile-2 | [EleutherAI/proof-pile-2](https://huggingface.co/datasets/EleutherAI/proof-pile-2) | 55B | 5% | Open |

---

## Curriculum Warmup

Before the main run, train on clean structured English to stabilise LTI dynamics:

| Dataset | HuggingFace | Tokens | Purpose |
|---|---|---|---|
| Cosmopedia v2 (middle school) | `HuggingFaceTB/cosmopedia-v2` | ~500M sample | Structured educational English |
| TinyStories | `roneneldan/TinyStories` | ~470M | Grammatical structure |

---

## Post-Training (SFT + DPO)

| Dataset | HuggingFace | Samples | Purpose |
|---|---|---|---|
| Tulu 3 SFT Mixture | [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | ~326K | Instruction following |
| OpenHermes 2.5 | [teknium/OpenHermes-2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5) | ~1M | General instruction pairs |
| Magpie-Pro | [Magpie-Align/Magpie-Pro-300K-Filtered](https://huggingface.co/datasets/Magpie-Align/Magpie-Pro-300K-Filtered) | ~300K | Synthetic instructions |
| UltraFeedback | [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) | ~64K | DPO preference alignment |

---

## Token Budget Recommendations

| Variant | Chinchilla-optimal | Recommended (looped) | Notes |
|---|---|---|---|
| 1B | ~20B tokens | ~10–15B tokens | Validate pipeline on `sample-10BT` first |
| 3B | ~60B tokens | ~30–50B tokens | Sweet spot for single-GPU training |
| 10B | ~200B tokens | ~100–150B tokens | Multi-GPU required |
| 50B+ | ~1T+ tokens | ~500B+ tokens | Cluster-scale |

The looped architecture is more sample-efficient than a standard transformer — same validation loss is reachable with fewer tokens due to the recurrent depth multiplier. A model trained with 16 loops on 50B tokens achieves computational depth equivalent to ~800B tokens in a standard transformer.
