# TinySense+

Code for **TinySense+: Entropy-Aware CSI Compression for Scalable and Adaptive Wi-Fi Sensing** (journal extension under review at IEEE Transactions on Mobile Computing).

- **TinySense+ (this repository):** Phuc H. Nguyen, Toan Gian, Cuong D. Do, Symeon Chatzinotas, and Van-Dinh Nguyen — [arXiv v2](https://arxiv.org/abs/2601.15838v2) · [Project page](https://phucngvinuni.github.io/TinySense/)
- **TinySense (base conference paper):** Toan Gian, Dung T. Tran, Viet Quoc Pham, Francesco Restuccia, and Van-Dinh Nguyen — *IEEE PerCom 2026* ([IEEE Xplore](https://doi.org/10.1109/PerCom67906.2026.11524557) · [arXiv v1](https://arxiv.org/abs/2601.15838v1) · [Original code](https://github.com/Toandinh1/TinySense-PerCom2026))

> **Versioning note:** `arXiv:2601.15838v1` is the *TinySense* conference paper (Gian et al., IEEE PerCom 2026), whereas `arXiv:2601.15838v2` is the *TinySense+* journal extension (Nguyen et al., 2026) implemented in this repository.

TinySense+ builds on [TinySense](https://github.com/Toandinh1/TinySense-PerCom2026): the edge device
encodes Wi-Fi CSI into a short sequence of VQ indices, a learned causal entropy model drives
arithmetic coding of those indices, rate-aware training makes the indices cheaper to code, and a
prefix of the sequence can be sent with the rest completed at the server. The server reconstructs
the CSI and predicts 2-D human pose.

This repository covers the **MM-Fi** experiments (WiFi-CSI amplitude, 17 keypoints).

## Repository layout

```
train.py                      train + rate-distortion evaluation
evaluate.py                   evaluate a saved checkpoint
configs/mmfi_split.yaml       MM-Fi split and loader settings
scripts/train_mmfi_k512.sh     training run (K = 512)
scripts/evaluate_mmfi_k512.sh  checkpoint evaluation (K = 512)
scripts/smoke_mmfi.sh          small training + evaluation check
tinysense_plus/
  models/                     encoder, decoder, discriminator, pose head, VQ + entropy model
  data/                       MM-Fi WiFi-CSI dataset and loaders
  engine.py                   training loop, validation, rate-distortion evaluation
  metrics.py                  NMSE, PCK, MPJPE, PA-MPJPE
  channel.py                  synthetic index-corruption channel
```

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.12 (CUDA), `vector-quantize-pytorch` 1.29.1 and `torchac` 0.9.3.
`torchac` compiles a small C++ extension on first import, so a C++ compiler and `ninja` must be
available. Training needs a CUDA GPU (about 8 GB of memory at batch size 128) and roughly 8 GB of
host RAM, because the validation and test frames are held in memory.

## Data

Download MM-Fi and point the code at the folder that contains `E01 ... E04`:

```
<MMFI_ROOT>/E01/S01/A01/wifi-csi/frame001.mat
<MMFI_ROOT>/E01/S01/A01/ground_truth.npy
```

Only the WiFi-CSI frames and `ground_truth.npy` are used; the first two coordinates of the 17
keypoints are the regression target.

## Training

```bash
export MMFI_ROOT=/path/to/MMFi_Dataset
bash scripts/train_mmfi_k512.sh
```

Training settings are defined in `scripts/train_mmfi_k512.sh`. Extra command-line arguments
are forwarded to `train.py` and override the script defaults.

Checkpoints (`best.pt`, `last.pt`), `config.json` and `results.json` are written to
`runs/mmfi/K<k>/`. One epoch took about 8 minutes on an RTX 4070; the final evaluation sweep over
all prefix ratios and error rates takes an hour or more.

For a small training and evaluation check:

```bash
bash scripts/smoke_mmfi.sh
```

### Evaluation

```bash
bash scripts/evaluate_mmfi_k512.sh
```

The evaluation script uses `runs/mmfi/K512/best.pt` and writes `results.json`. Set the
`CHECKPOINT` environment variable to use another checkpoint. Prefix ratios, error rates and
output paths are defined in the script; extra arguments are forwarded to `evaluate.py`.
All three scripts save console logs under `runs/`.

For every (prefix ratio, error rate) pair it reports NMSE (dB), PCK at thresholds 0.5 to 0.05 of
the torso length, MPJPE, PA-MPJPE, and the average coded size per CSI frame together with the
compression ratio against the 13,680-byte raw frame and against fixed-length index coding.

Checkpoints are plain `state_dict`s plus the training config and are loaded with
`torch.load(..., weights_only=True)`.


## Citation

**TinySense+ (journal extension, under review at IEEE TMC — `arXiv:2601.15838v2`):**

```bibtex
@misc{nguyen2026tinysenseplus,
  title  = {TinySense+: Entropy-Aware CSI Compression for Scalable and Adaptive Wi-Fi Sensing},
  author = {Nguyen, Phuc H. and Gian, Toan and Do, Cuong D. and Chatzinotas, Symeon and Nguyen, Van-Dinh},
  year   = {2026},
  note   = {Journal extension of TinySense (Gian et al., IEEE PerCom 2026); under review at IEEE TMC},
  url    = {https://arxiv.org/abs/2601.15838v2}
}
```

**TinySense (base conference paper, IEEE PerCom 2026 — `arXiv:2601.15838v1`):**

```bibtex
@inproceedings{gian2026tinysense,
  title     = {TinySense: Effective CSI Compression for Scalable and Accurate Wi-Fi Sensing},
  author    = {Gian, Toan and Tran, Dung T. and Pham, Viet Quoc and Restuccia, Francesco and Nguyen, Van-Dinh},
  booktitle = {2026 IEEE International Conference on Pervasive Computing and Communications (PerCom)},
  year      = {2026},
  doi       = {10.1109/PerCom67906.2026.11524557},
  url       = {https://arxiv.org/abs/2601.15838v1}
}
```

> Please use the BibTeX entry corresponding to the paper you build on (`arXiv:2601.15838v1` for *TinySense* vs. `arXiv:2601.15838v2` for *TinySense+*).

See [NOTICE.md](NOTICE.md) for third-party code and dependency notices.
