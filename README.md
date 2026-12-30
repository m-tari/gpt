# GPT from Scratch

An educational, character-level GPT implementation in PyTorch. The project includes decoder-only Transformer components, training and checkpoint helpers, and text generation. The `notebooks/usage.ipynb` notebook demonstrates training on Tiny Shakespeare and generating text.

## Quick start

Use Python 3.10 or newer within the support range of your PyTorch installation.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install the package and Jupyter, then open the example notebook:

```bash
python -m pip install --upgrade pip
python -m pip install -e . jupyter
jupyter notebook notebooks/usage.ipynb
```

The notebook downloads the Tiny Shakespeare text from [karpathy/char-rnn](https://github.com/karpathy/char-rnn) when run. It trains a small model and can take some time; CUDA is used automatically when available. Checkpoints are saved locally and are excluded from Git.

## Project layout

```text
src/gpt/
  data/       Character vocabulary, tokenization helpers, and batch loading
  model/      GPT, Transformer, attention, and KV-cache components
  train.py    Training and validation loop
  generate.py Text generation
  checkpoint.py Save and resume training checkpoints
notebooks/
  usage.ipynb End-to-end training and generation example
```

## Data and licensing

The dataset and generated model checkpoints are not included in this repository. The notebook fetches its training text from the upstream URL above; review upstream terms before redistributing that text or any derived artifacts. The MIT license in this repository applies to the project source code, not third-party content.

## Acknowledgments

The example notebook uses the Tiny Shakespeare text made available in Andrej Karpathy's [`char-rnn` repository](https://github.com/karpathy/char-rnn). Thanks to Andrej Karpathy for making it available as an example corpus.

This project was also built while following NeetCode's **Build GPT** course.
