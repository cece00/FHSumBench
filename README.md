# FHSumBench

The data and code for the paper [Evaluating LLMs' Assessment of Mixed-Context Hallucination Through the Lens of Summarization](https://arxiv.org/abs/2503.01670).

FHSumBench is a summarization benchmark for telling apart **factual hallucinations** (content that is not supported by the source document but is true according to world knowledge) and **non-factual hallucinations** (content that is neither supported by the source nor true). It is built from XEnt and FactCollect, whose documents come from XSum and CNN/DailyMail. 

## Data

`FHSumBench_data.json` is a JSON list of 1,336 samples.

| Label | Meaning | # Samples |
|---|---|---|
| `factual_hallu` | The summary has a hallucination that is true according to world knowledge | 501 |
| `non_factual_hallu` | The summary has a hallucination that is not true | 410 |
| `no_hallu` | The summary has no hallucination | 425 |
| **Total** | | **1,336** |

Each sample has these fields:

```json
{
    "source": "The source document ...",
    "summary": "The summary to evaluate ...",
    "label": "factual_hallu | non_factual_hallu | no_hallu",
    "id": 639,
    "hallu_span": "The hallucinated span in the summary"
}
```

- `id`: an integer sample ID.
- `hallu_span`: the hallucinated text in the summary. For an injected hallucination this is the inserted entity description. For a hallucination kept from XEnt it is the annotated entity. It is an empty string for `no_hallu` samples.

Load it with:

```python
import json

with open("FHSumBench_data.json") as f:
    data = json.load(f)
```

## Code

- `data_construction/`: scripts that build the benchmark. `build_data.md` gives the steps.
  - `rmv_nonfactual.py`: removes non-factual hallucinated entities from XEnt.
  - `ner.py`: extracts entities with spaCy.
  - `add_wiki.py`: matches entities to Wikidata descriptions.
  - `inject_hallu.py`: inserts factual and non-factual hallucinations into summaries.
- `method/`: evaluation methods.
  - `concurrent_retrieve.py` and `reflection_retrieve.py`: retrieval-based evaluators.
  - `score.py`: computes per-class accuracy, overall accuracy, precision, recall and F1. A prediction is a pair of booleans (`Faithfulness`, `Factuality`), mapped to labels as follows: (False, True) → `factual_hallu`, (False, False) → `non_factual_hallu`, (True, True) → `no_hallu`.

File paths in the scripts are placeholders. Set them before running.

## Citation

```bibtex
@inproceedings{qi-etal-2025-evaluating,
    title = "Evaluating {LLM}s' Assessment of Mixed-Context Hallucination Through the Lens of Summarization",
    author = "Qi, Siya  and
      Cao, Rui  and
      He, Yulan  and
      Yuan, Zheng",
    editor = "Che, Wanxiang  and
      Nabende, Joyce  and
      Shutova, Ekaterina  and
      Pilehvar, Mohammad Taher",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2025",
    month = jul,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-acl.847/",
    doi = "10.18653/v1/2025.findings-acl.847",
    pages = "16480--16503",
    ISBN = "979-8-89176-256-5"
}
```
