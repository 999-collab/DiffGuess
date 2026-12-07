# DiffGuess

## Background

This repository provides an open-source implementation for the paper: ***DiffGuess: Cluster-Conditioned Targeted Password Guessing via Latent Differential Representations***

## Environment

```bash
pip install -r requirements.txt
```

## Data format

Each line contains a source–target password pair separated by ` &# #& ` (configurable via `--delimiter`):

```
source_password &# #& target_password
```

## Usage

1) Stage 1 pretraining:

```bash
python main.py pretrain --train-file /path/to/train.txt --out-dir ./checkpoints/stage1
```

2) Differential vector extraction and clustering:

```bash
python main.py cluster --train-file /path/to/train.txt --stage1-ckpt ./checkpoints/stage1/stage1_model.pth --out-dir ./checkpoints/clusters
```

3) Stage 2 cluster-conditioned training:

```bash
python main.py train --train-file /path/to/train.txt --stage1-ckpt ./checkpoints/stage1/stage1_model.pth --cluster-dir ./checkpoints/clusters --out-dir ./checkpoints/stage2
```

4) Candidate generation:

```bash
python main.py generate --test-file /path/to/test.txt --stage2-ckpt ./checkpoints/stage2/stage2_model.pth --cluster-dir ./checkpoints/clusters --out-file ./outputs/guesses.txt
```
