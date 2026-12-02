# Lab 3 – Developing a Tiny Transformer Language Model

**Module:** PUSL 3205 – Large Language Models and Generative AI
**Topic:** Building and training a Transformer language model from scratch
**Language:** Python (Jupyter / Google Colab)
**Libraries:** PyTorch, Hugging Face `datasets`, Matplotlib, Gradio

A character-level, decoder-only Transformer built from its basic parts and trained on a small slice of the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset. The notebook covers data preparation, model implementation, training and evaluation (validation loss and perplexity), text generation, experiments with model settings, and saving/reloading the trained model.

## Dataset

- **Source:** `roneneldan/TinyStories` (Hugging Face)
- **Subset used:** first 2,000 training stories and the first 200 validation stories
- **Story length:** average 850 characters (min 274, max 4,123)
- **Tokenizer:** character level, vocabulary of 80 characters
- **Sequences:** blocks of 128 characters, with the target shifted one character ahead of the input
  - Train: 13,319 sequences
  - Validation: 1,215 sequences

## Model architecture

Implemented in PyTorch without using prebuilt Transformer layers:

- Token embeddings + learned positional embeddings
- Masked (causal) multi-head self-attention
- Feed-forward layers (4× expansion, ReLU)
- Residual connections and layer normalization (pre-norm)
- Dropout (0.1)
- Output linear layer over the vocabulary
- Text generation with temperature and top-k sampling

**Base configuration:** 2 layers, 4 heads, embedding size 128, about **0.43M parameters**.

**Training setup:** cross-entropy loss, AdamW optimizer, learning rate 3e-4, batch size 64, seed 1337.

## Pipeline

1. Load and explore the dataset
2. Character-level tokenization
3. Build input/target sequences (target shifted by one)
4. Build the Transformer
5. Initialise model, loss function and optimizer
6. Train, monitor and evaluate (train/validation loss and perplexity per epoch)
7. Generate stories from a prompt
8. Experiment with number of layers, number of heads and number of epochs
9. Save and reload the model (weights, config and vocabulary)
10. Optional: chat window with Gradio

## Results

Base model (2 layers, 4 heads, 5 epochs): validation loss fell from 2.39 to **1.79** and perplexity from 10.91 to **5.99**.

Each setting was changed one at a time (5 epochs unless stated):

| Run | Layers | Heads | Epochs | Train loss | Val loss | Perplexity | Time |
|-----|:------:|:-----:|:------:|-----------:|---------:|-----------:|-----:|
| base | 2 | 4 | 5 | 1.9022 | 1.7899 | 5.99 | ~19s |
| layers4 | 4 | 4 | 5 | 1.7774 | 1.6238 | 5.07 | ~37s |
| heads8 | 2 | 8 | 5 | 2.0219 | 1.9030 | 6.71 | ~30s |
| **epochs15** | 2 | 4 | 15 | **1.4056** | **1.3056** | **3.69** | ~59s |

(Timings are from a Colab GPU.)

### Key findings

- Training for **15 epochs** gave the largest improvement, and the loss was still falling, so there was no sign of overfitting.
- **4 layers** also helped, at roughly twice the training time.
- **8 heads** made the result worse. With the embedding size fixed at 128, each head only gets 16 dimensions instead of 32, which may explain it, but this was not tested.
- Each setting was run once. The base run and the 15-epoch run differ at epoch 5 (1.7899 vs 1.8515 validation loss) despite identical settings, so small differences may be random variation and only the large changes are clear.
- Validation loss was lower than training loss in every run, likely because training loss is averaged over the epoch with dropout on, while validation is measured afterwards with dropout off.
- Perplexity here is **per character**, so it cannot be compared directly with word-level models.

### Generated text

After 5 epochs the output looks like English but is mostly invented words, for example *"Sarcame a fond tice tin a was so the the say she said..."*. Short common words ("she said", "he saw") appear, so the model has picked up some spelling but not grammar or meaning. The 15-epoch model produces more real words ("they", "play", "friends") but the grammar is still wrong. This is expected for a 0.43M-parameter model trained on 2,000 stories.

## Getting started

### Requirements

- Python 3.8+
- PyTorch, `datasets`, Matplotlib, Gradio
- A GPU is recommended. The experiment cell is slow on CPU.

```bash
pip install torch datasets matplotlib gradio jupyter
```

### Run

```bash
jupyter notebook Lab_03.ipynb
```

Or upload `Lab_03.ipynb` to Google Colab (with a GPU runtime) and run all cells.

Notes:
- `load_dataset` prepares the whole TinyStories training split (about 2.1M stories) even though only 2,000 are used, so the first run takes a while and downloads roughly 1 GB.
- The Gradio chat window needs `share=True` on hosted notebooks such as Colab, and the temporary public link depends on Gradio's share service being reachable.

## Saved model

The notebook saves `tiny_transformer.pt`, containing the weights (`state_dict`), model config and the character vocabulary (`stoi` / `itos`), then reloads it to confirm generation still works.

## Repository contents

```
.
├── Lab_03.ipynb   # Full notebook: code, outputs and written observations
└── README.md
```

## Limitations and next steps

- Only 2,000 stories and a character-level vocabulary keep training fast but limit quality; the output is not yet fluent.
- A larger dataset, longer training, more layers, or a subword tokenizer would be natural next steps.
- Experiments were single runs, so repeating them with several seeds would give more reliable comparisons.
