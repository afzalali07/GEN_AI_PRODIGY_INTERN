# Prodigy InfoTech Generative AI Internship (`GEN_AI_PRODIGY_INTERN`)

Repository containing Generative AI internship projects and experiments by `afzalali07`.

## Tasks

| Task | Description | Key Highlights | Folder |
| --- | --- | --- | --- |
| **Task 1** | Text Generation & Fine-Tuning with GPT-2 | Fine-tuned `gpt2` (124.4M params) on a 100-entry structured corpus (`81.15%` validation perplexity reduction: `268.17` → `50.56`) + Greedy, Beam, Top-K, Top-P, and combined decoding comparisons. | [Task 1](./Task%201/README.md) |

## Quick Start (Task 1)

```bash
pip install -r "Task 1/requirements.txt"
python "Task 1/src/train.py" --epochs 5 --batch-size 4 --lr 5e-5 --max-length 112
python "Task 1/src/evaluate.py" --max-length 112 --max-new-tokens 100 --seed 42
python "Task 1/src/generate.py" --model finetuned --strategy all
```

## Contributing Workflow

New tasks and enhancements are developed on feature branches and merged into `main` via Pull Requests.
