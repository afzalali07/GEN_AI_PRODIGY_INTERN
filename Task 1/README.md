# Task 1: GPT-2 Fine-Tuning & Text Generation

Fine-tuning OpenAI's **GPT-2 (`gpt2`, 124.4M parameters)** on a custom structured corpus so that generated continuations mimic both the **literary field-journal style** and the **entry structure** (`Observation` + `Reflection`), paired with a side-by-side exploration of the decoding strategies from Hugging Face's [*How to generate text*](https://huggingface.co/blog/how-to-generate) guide.

## Folder Structure

```text
Task 1/
├── data/
│   ├── train_corpus.txt               # 100 structured field-journal entries
│   └── val_corpus.txt                 # 15 held-out validation entries
├── src/
│   ├── __init__.py
│   ├── dataset.py                     # StructuredCorpusDataset with EOS boundaries
│   ├── model_utils.py                 # Offline-aware GPT-2 loader & perplexity eval
│   ├── train.py                       # AdamW + cosine warmup fine-tuning pipeline
│   ├── generate.py                    # CLI & helpers for 5 decoding strategies
│   └── evaluate.py                    # Base vs. Fine-Tuned perplexity & sample report
├── outputs/
│   ├── training_metrics.json          # Epoch-by-epoch train/val loss & perplexity
│   ├── eval_summary.json              # Base vs. Fine-Tuned quantitative summary
│   └── decoding_comparison.md         # Side-by-side generated samples
├── Task_1_GPT2_Text_Generation.ipynb  # Interactive notebook workflow
├── requirements.txt
└── README.md
```

## Custom Dataset Format

Each entry in `data/train_corpus.txt` (`100` entries) and `data/val_corpus.txt` (`15` entries) follows a consistent three-part field-journal format (68–87 tokens per entry including `<|endoftext|>`):

```text
[Entry #001 | Sector: Glass Dunes]
Observation: At dusk the solar sails fold like origami petals against the amber horizon. Instruments record a faint harmonic hum along the northern ridge, as though the buried glass remembers every footstep that crossed it.
Reflection: When a machine learns patience from the desert, even silence becomes a form of telemetry.
```

During tokenization (`src/dataset.py`), each entry is terminated with `<|endoftext|>` and padding tokens are masked with `-100` in `labels` so cross-entropy loss is computed strictly on the text and stop boundary.

## Decoding Strategies Implemented (`src/generate.py`)

Following Hugging Face's [*How to generate text*](https://huggingface.co/blog/how-to-generate):
1. **Greedy Search** (`do_sample=False`): Selects the highest-probability token at each step; deterministic, but prone to repetitive loops.
2. **Beam Search** (`num_beams=5`, `no_repeat_ngram_size=2`, `early_stopping=True`): Explores multiple candidate sequences and suppresses 2-gram repetition.
3. **Top-K Sampling** (`do_sample=True`, `top_k=50`, `temperature=0.8`): Restricts sampling to the 50 most likely next tokens.
4. **Top-P (Nucleus) Sampling** (`do_sample=True`, `top_k=0`, `top_p=0.92`, `temperature=0.8`): Dynamically selects the smallest token set whose cumulative probability reaches `0.92`.
5. **Combined Top-K + Top-P + Temperature** (`top_k=50`, `top_p=0.92`, `temperature=0.75`, `repetition_penalty=1.05`): Balances stylistic creativity, coherence, and structure.

## Fine-Tuning Results

Fine-tuned `gpt2` (`124,439,808` parameters) for `5` epochs (`batch_size=4`, `lr=5e-5`, `max_length=112`, cosine schedule with 10% warmup), keeping the best validation checkpoint:

| Model / Checkpoint | Validation Loss | Validation Perplexity |
| --- | ---: | ---: |
| Base `gpt2` (Epoch 0) | `5.5916` | `268.17` |
| Fine-Tuned `gpt2-finetuned` (Best, Epoch 2) | `3.9231` | `50.56` |

- **Perplexity reduction:** `81.15%` on the 15 held-out validation entries (`outputs/training_metrics.json`, `outputs/eval_summary.json`).
- **Behavioral shift:** Base `gpt2` outputs generic prose and ignores the `Observation:` → `Reflection:` format, whereas the fine-tuned model consistently generates atmospheric field-journal observations followed by concise aphoristic reflections and terminates cleanly at `<|endoftext|>` (`outputs/decoding_comparison.md`).

> **Note on model weights:** `Task 1/models/` is excluded via `.gitignore` because GPT-2 checkpoints exceed GitHub's 100 MB file size limit. Running `train.py` recreates `Task 1/models/gpt2-finetuned/` locally.

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r "Task 1/requirements.txt"
   ```

2. **Fine-tune GPT-2 on the custom corpus:**
   ```bash
   python "Task 1/src/train.py" --epochs 5 --batch-size 4 --lr 5e-5 --max-length 112
   ```

3. **Evaluate Base vs. Fine-Tuned GPT-2 & regenerate comparison report:**
   ```bash
   python "Task 1/src/evaluate.py" --max-length 112 --max-new-tokens 100 --seed 42
   ```

4. **Generate text from any prompt (single strategy, all strategies, or interactive mode):**
   ```bash
   python "Task 1/src/generate.py" --model finetuned --strategy all --prompt "[Entry #119 | Sector: Aurora Vault]\nObservation:"
   python "Task 1/src/generate.py" --model finetuned --strategy combined --interactive
   ```
