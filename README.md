# Evaluating LLMs on Implicit Hate Speech and Offensive Language Detection

This repository holds the data and model outputs from a research study. The study asks how well current large language models tell **implicit hate speech** apart from **explicit hate speech** and **non-hateful content**, and how well they detect offensive language.

Four LLMs were run zero-shot on more than 32,000 labeled social media posts. Each model's prediction is stored next to the ground-truth label, so you can reproduce the results or extend them.

## Models evaluated

| Model | Provider |
|---|---|
| Llama | Meta |
| DeepSeek | DeepSeek |
| GPT-4.1 | OpenAI |
| GPT-5.1 | OpenAI |

## Datasets

| File | Rows | Task | Labels |
|---|---|---|---|
| `Hate_Final (3).csv` | 24,040 | 3-class hate speech | `not_hate` (13,291), `implicit_hate` (8,681), `explicit_hate` (2,068) |
| `Offensive_Lang_Final (3).csv` | 8,270 | Binary offensive language | `Offensive` (6,522), `Not Offensive` (1,748) |

Both files have the same columns:

| Column | Description |
|---|---|
| `text` | The input post |
| `label` | Ground-truth label |
| `llama`, `deepseek`, `gpt-4.1`, `gpt-5.1` | Each model's predicted label |

> **Content warning:** both datasets contain hateful and offensive language. They are shared for research only.

## Results

These scores are computed directly from the CSVs in this repo. Macro-F1 weights every class equally, which matters because the classes are imbalanced.

**Hate speech (3-class)**

| Model | Accuracy | Macro-F1 |
|---|---|---|
| GPT-4.1 | **0.607** | **0.532** |
| GPT-5.1 | 0.574 | 0.495 |
| Llama | 0.489 | 0.398 |
| DeepSeek | 0.332 | 0.310 |

**Offensive language (binary)**

| Model | Accuracy | Macro-F1 |
|---|---|---|
| GPT-4.1 | **0.581** | **0.538** |
| GPT-5.1 | 0.561 | 0.526 |
| Llama | 0.536 | 0.509 |
| DeepSeek | 0.502 | 0.485 |

### Key findings

- **Implicit hate is the hard case.** Llama and DeepSeek predict `explicit_hate` far more often than it actually occurs (about 8,000–8,900 predictions against 2,068 true cases). They tend to treat subtle, coded hate as overt.
- **GPT-4.1 did best on both tasks**, slightly ahead of GPT-5.1.
- **All models under-flag offensive language.** About 79% of the offensive dataset is labeled `Offensive`, but every model predicts it for roughly half or less of the posts.

## Reproducing the metrics

```python
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("Hate_Final (3).csv")
for model in ["llama", "deepseek", "gpt-4.1", "gpt-5.1"]:
    # a handful of responses include an explanation after the label; keep the first line only
    pred = df[model].astype(str).str.split("\n").str[0].str.strip()
    print(model,
          f"acc={accuracy_score(df.label, pred):.3f}",
          f"macroF1={f1_score(df.label, pred, average='macro'):.3f}")
```

## Tech stack

Python · pandas · scikit-learn · LLM APIs (OpenAI, DeepSeek, Llama)
