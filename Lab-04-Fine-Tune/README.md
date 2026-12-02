# Lab 4 – Fine-tuning a Generative Language Model with LoRA

**Module:** PUSL 3205 – Large Language Models and Generative AI
**Topic:** Parameter-efficient fine-tuning (LoRA / QLoRA)
**Language:** Python (Google Colab, Tesla T4 GPU, 14.56 GB)
**Libraries:** `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `torchao`, `sacrebleu`, Matplotlib, pandas

A small instruction-tuned model, **Qwen2.5-0.5B-Instruct**, is adapted to a narrow domain using LoRA. The domain is a made-up university shop called **Campus Essentials**. The model is trained on 40 question-and-answer pairs about the shop. The original and fine-tuned models are then asked the same questions and compared using BLEU, chrF and a simple key-fact check. The notebook also includes a switch for QLoRA (4-bit loading), which lets larger models fit on a small GPU.

## Dataset

- 40 hand-written question-and-answer pairs about Campus Essentials: products, prices, opening hours, payments, returns/exchanges, printing, reservations, bulk orders and other services.
- The shop and all its details are fictional and were created for this lab.
- Each pair is turned into a chat conversation with the model's own chat template, so training uses the same format as the test questions.
- Checks in the notebook confirm there are at least 30 pairs, no duplicate questions, and that no test question (other than group A) appears in the training data.

## Method

| Setting | Value |
|---------|-------|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` (494M parameters, loaded in float32) |
| Method | LoRA via PEFT (QLoRA available with `USE_QLORA = True`) |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Trainable parameters | 8,798,208 of 502,830,976 (**1.75%**) |
| Trainer | TRL `SFTTrainer` |
| Epochs / batch size / learning rate | 10 / 4 / 2e-4 (100 steps), fp16, seed 42 |
| Training time | about 32 seconds on a T4 |

The first attempt used only 10 examples for 3 epochs (6 optimizer steps). The model did not pick up the shop facts and BLEU was identical to the original model (1.12 for both). The final version uses 40 examples for 10 epochs.

## Pipeline

1. Install libraries and check the GPU
2. Load the base model and tokenizer
3. Create the dataset
4. Record the **original** model's answers to the test questions
5. Apply the chat template
6. Configure LoRA
7. Fine-tune with `SFTTrainer` and plot the training loss
8. Save the LoRA adapter and reload it to check it still works
9. Compare original and fine-tuned answers and compute metrics

## Test questions

| Group | Description | Count |
|-------|-------------|------:|
| A | Questions taken from the training data | 3 |
| B | Reworded versions of training questions | 6 |
| C | Unseen questions about things the shop's data does not cover | 4 |
| D | General knowledge ("What is the capital of France?") | 1 |

## Results

Training loss fell from **3.95 to 0.08** over 100 steps.

Metrics on the six reworded (group B) questions:

| Model | Key fact correct (of 6) | BLEU | chrF |
|-------|:-----------------------:|-----:|-----:|
| Original | 0 | 0.49 | 17.88 |
| Fine-tuned | 2 (1 after manual check) | 35.46 | 61.90 |

### Key findings

- **Seen questions (A):** all three were answered correctly in the short style of the training answers. The original model said it had no access to the information, refused, or invented details.
- **Reworded questions (B):** mixed. The StudyPack Mini price was correct, but the other five answers had the right format and the wrong detail (for example 10% instead of 13%, 9:30 AM instead of 8:30 AM, LKR 4,200 instead of LKR 3,200).
- **The key-fact check overstates accuracy.** It counted the colour-printing answer "LKR 150" as correct because it contains the characters "50". Checked by hand, the real score is **1 out of 6**.
- **BLEU and chrF rose sharply**, but they mostly show that the answers copy the wording and length of the references, not that the facts are right. Only six questions were used, so the numbers are not very stable.
- **Unseen questions (C):** the fine-tuned model never said it did not know. It answered "Yes" to laptop chargers, gift wrapping and hoodies, which is a confident invention about a specific shop. This would mislead customers in a real assistant.
- **General knowledge (D):** the answer was unchanged, so the model kept this ability, though one question is weak evidence.
- With 40 pairs, the model learned the **answer style** better than the **facts**.

## Getting started

### Requirements

- Python 3.10+
- A GPU is strongly recommended (the notebook was run on a Colab T4)

```bash
pip install -q transformers datasets peft trl accelerate bitsandbytes sacrebleu "torchao>=0.16.0" matplotlib pandas jupyter
```

Versions used in the notebook: transformers 5.22.1, datasets 4.8.5, peft 0.21.2, trl 1.19.0, accelerate 1.15.0, bitsandbytes 0.50.2.

### Run

```bash
jupyter notebook Lab_4.ipynb
```

Or upload `Lab_4.ipynb` to Google Colab with a GPU runtime and run all cells. The base model (about 1 GB) downloads from Hugging Face on first run.

## Outputs

- `campus_essentials_lora/final_adapter/`: the saved LoRA adapter and tokenizer
- `comparison_results.csv`: original vs fine-tuned answers for every test question

These are generated when you run the notebook.

## Repository contents

```
.
├── Lab_4.ipynb   # Full notebook: code, outputs and written observations
└── README.md
```

## Limitations and next steps

- Forty examples are too few for the model to learn facts reliably, so it cannot be trusted on details.
- The substring key-fact check and the small test set make the metrics weak. Manual checking or a larger test set would be more reliable.
- A larger and more varied dataset, including examples where the correct answer is that the shop does not offer something, would be the next step to reduce confident wrong answers on unseen questions.
