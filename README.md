## Generative-LSTMs

A lightweight pipeline for encoding MIDI files into a compact text representation, training an LSTM on that representation, and generating new MIDI samples.

### Features
- Encode a directory of `.mid` files into a single text dataset.
- Convert encoded text samples back to `.mid`.
- Basic LSTM model utilities for training and sampling.

### Installation
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

If you use GPU TensorFlow, ensure proper CUDA/cuDNN setup as required by your environment.

### Data and Large Files
- This repository intentionally ignores heavy folders like `Datasets/`, `Models/`, `Soundfonts/`, and other large binaries via `.gitignore`. Keep them locally.
- Optionally use Git LFS if you want to track a few small `.mid` or `.h5` artifacts.

### Quickstart
Compile a dataset from a directory of MIDI files and produce a small demo `.mid`:
```bash
python MidiEncoder.py --input-dir Datasets/raw/test --output-dir Encoding --name demo --max-songs 20
```

This generates:
- `Encoding/demo.txt` – the encoded dataset
- `Encoding/demo.mid` – a short MIDI compiled from the same encoding for sanity check

### Training (outline)
The `Model` class in `Model.py` expects a path to a text dataset produced by `MidiEncoder`:
```python
from Model import Model

m = Model(dataset_path="Encoding/demo.txt", max_gb=1)
m.compile()
# m.train(epochs=..., save_dirpath="Models", save_step=100)
```

### Notes
- MIDI processing uses `py_midicsv`.
- Large dataset directories are not committed; see `.gitignore` for details.
- For notebooks, consider clearing outputs before committing.
