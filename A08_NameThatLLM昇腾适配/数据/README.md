# Name That LLM: V2 Generated Responses (R2.2)

> 2,286 labeled responses from 18 models across 127 reconstructed prompts · License: CC-BY-SA-4.0

## What is in V2?

Given a short English passage, can you tell which of 18 language models wrote it? V2 adds **2,286 newly generated, labeled passages** for that task. Each of 127 writing prompts has one response from each model. In `v2.csv`, use **`text` as the input and `model` as the label**. The other columns let you check the collection or build a split by prompt family.

V0 is the original competition training file. It contains 2,699 labeled passages across 150 prompt IDs. V2 is an independent augmentation for the training side of our local split. Get the original file from the organizers. [Competition data](https://www.kaggle.com/competitions/name-that-llm/data)

## How the passages were collected

The competition provides anonymized prompt IDs and the answers written for each ID. We read the official training-side answers for a prompt and inferred the writing task they had in common. We wrote a new English prompt for that task. For example, for one group we asked for a lyrical paragraph about the Voyager Golden Record and what a sound on it might mean to a distant listener. The prompts in this release are our reconstructions.

We froze the R2.2 wording and assigned a target of 40–250 words to each model–prompt pair, sampling on a log scale. Each request asked for one paragraph on a single line, without headings or lists. Each model answered in a fresh conversation. Retries kept the exact prompt and word target. The collection filled missing pairs in the following order.

| Collection channel | Accepted passages |
| --- | ---: |
| Kaggle Benchmarks | 262 |
| Google Cloud Agent Platform | 373 |
| Alibaba Cloud Bailian | 508 |
| PackyAPI | 1,143 |

For Kaggle runs we matched the model identifier, submitted prompt and returned passage against the run artifact. For the other channels we matched the requested and returned model identifiers, response text and response ID against the saved receipt. For Google Cloud Gemini responses we also checked the native `modelVersion`. Model identity on third-party routes relies on what the service reported. All 2,286 prompt hashes matched the frozen requests. Normalizing Unicode, case and whitespace found zero duplicate V2 texts and zero exact text matches against V0.

## How closely does V2 resemble the official training data?

![Cumulative distribution of V0 and V2 passage lengths](https://api.kaggle.com/v1/datasets/download/rushkiller/name-that-llm-v2-r22/response-length.png)

| Passage statistic | V0 training (2,285) | V2 (2,286) |
| --- | ---: | ---: |
| Word count, 10th / 50th / 90th percentile | 48 / 100 / 203 | 48 / 97 / 207 |
| Contains an em dash | 38.9% | 28.4% |
| Contains a line break | 0 | 0 |

The lengths track closely, while punctuation differs. On 2,285 pairs matched by prompt and model, a logistic regression using 25 style features could distinguish V0 from V2 with **ROC AUC 0.662** and **61.9% balanced accuracy**. This source-detection experiment used five folds grouped by prompt family (123 families). Seventeen of the 18 models were collected through a single channel each, so channel effects and model style are difficult to disentangle.

## Does the extra training data help model identification?

We held out all official responses for 23 prompts, leaving 2,285 V0 passages for training and 414 for evaluation. Every candidate model has 23 responses in the holdout. All V2 prompts and their related prompt IDs fall on the training side. For each row below we fit the same linear SVM from scratch on response text, using character and word TF-IDF plus style features. Vocabularies and scaling were fitted on that row's training data.

The competition uses **balanced accuracy**, the mean recall across the 18 model labels. We also report macro-F1, the mean of the per-model F1 scores. These are local development results. [Official evaluation metric](https://www.kaggle.com/competitions/name-that-llm/overview/evaluation)

![Balanced accuracy of three training sets on the official holdout](https://api.kaggle.com/v1/datasets/download/rushkiller/name-that-llm-v2-r22/held-out-evaluation.png)

| Training data | Passages | Correct / 414 | Balanced accuracy | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| V0 training | 2,285 | 159 | 38.41% | 0.3520 |
| V2 | 2,286 | 129 | 31.16% | 0.3022 |
| V0 training + V2 | 4,571 | 164 | 39.61% | 0.3800 |

Adding V2 corrected 49 predictions and lost 44, for a net gain of five. The paired change was **+1.21 percentage points**. Resampling the 23 held-out prompts 100,000 times gave a 95% interval of **−2.42 to +5.07 points**. This holdout supports both a small loss and a gain for the fixed classifier. It has also been used in earlier experiments for model selection.

## Using the files

- `v2.csv` contains the generated passages. `id` identifies a row. `prompt_id` joins to the official prompt ID. `group_id` keeps related prompts together during cross-validation.
- `request_id` identifies a frozen prompt rendering. Pair it with `model` to identify a request. `prompt_version`, `prompt`, `prompt_sha256`, `target_words`, `word_count` and `source` describe how each passage was collected. Word counts use whitespace.
- `evaluate.py` reproduces the three classifier scores using Python 3.11, NumPy, pandas, SciPy and scikit-learn 1.6.1. Run `python evaluate.py /path/to/official/train.csv v2.csv`. The script selects the 127 V0 training prompts by joining to V2 and evaluates on the remaining 23.
- `response-length.png` and `held-out-evaluation.png` are the figures shown above.

**Credit.** Yao Yan, Martyna Plomecka, and Ashley Oldacre organized *Name That LLM* (Kaggle, 2026). The official corpus supplied the training-side prompt groups and the local evaluation passages. This release contains the newly generated responses and evaluation materials. The original competition files remain available under the organizers’ terms. [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) · [Competition rules](https://www.kaggle.com/competitions/name-that-llm/rules)

**License and attribution.** Cite rushkiller, *Name That LLM: V2 Generated Responses (R2.2)*, Kaggle, 2026, when reusing this release. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
