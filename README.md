
# ReadCT

[![DOI](https://img.shields.io/badge/DOI-10.2174%2F0115734056498625261015050759-blue)](https://doi.org/10.2174/0115734056498625261015050759)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Official code repository for:

**ReadCT: Parameter-Efficient 3D Chest CT Findings Generation Using Low-Rank Adaptation**

Maram Mahmoud A. Monshi and Fahad Mahmoud Monshi  
*Current Medical Imaging*, Volume 22, 2026.

**Published online:** 23 October 2026  
**DOI:** [10.2174/0115734056498625261015050759](https://doi.org/10.2174/0115734056498625261015050759)  
**Paper:** [Bentham Science](https://doi.org/10.2174/0115734056498625261015050759)  
**PubMed:** [PMID: 42983219](https://pubmed.ncbi.nlm.nih.gov/42983219/)

## Overview

ReadCT generates the Findings section of radiology reports from 3D chest CT volumes. The model combines a lightweight 3D CNN encoder, a PixelShuffle visual connector, a Transformer encoder, an LSTM decoder, and Low-Rank Adaptation (LoRA).

This repository provides the code for data preparation, model training, inference, evaluation, and ablation studies to support research reproducibility.

## Repository structure

- `src/`: model, dataset loader, splitting, and training
- `process/`: CT-RATE and BIMCV-R dataset preparation
- `inference/`: evaluation and additional analysis
- `experiments/`: reduced-budget ablation
- `tokenizer/`: BPE vocabulary and merges

## Data

- [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE): training and evaluation (3,039 held-out CT volumes)
- [BIMCV-R](https://huggingface.co/datasets/cyd0806/BIMCV-R): external evaluation (1,515 studies)

Datasets and model checkpoints are not included. Dataset access is subject to the original providers' terms.

## Environment

Install a PyTorch build suitable for your device, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Training

From the repository root:

```bash
python -m src.train \
  --train-csv /path/to/train_sub.csv \
  --valid-csv /path/to/valid_sub.csv \
  --train-root /path/to/train_fixed \
  --valid-root /path/to/valid_fixed \
  --batch-size 16 --epochs 4 --lr 1e-4
```

The implementation uses patient-level splitting (`CaseID`, seed 42), a 10,000-token BPE tokenizer, and LoRA with rank 8 and alpha 16.

The source applies Kornia 3D affine augmentation; the paper describes depth flips and 90° rotations.

## Evaluation

- `inference/ctrate.ipynb`: CT-RATE held-out evaluation
- `inference/bimcvr.ipynb`: BIMCV-R external evaluation
- `inference/analysis.ipynb`: F1-RadGraph and dataset-shift analysis
- `experiments/ablation.ipynb`: four-variant ablation study

Inference requires the trained checkpoint. Additional analysis and ablation notebooks require the corresponding prediction files or experimental outputs.

## Results

| Dataset | BLEU-4 | METEOR | ROUGE-L | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: |
| CT-RATE | 29.17 | 44.07 | 45.28 | 89.51 |
| BIMCV-R | 0.07 | 11.38 | 10.43 | 81.26 |

Results are reported on a 0–100 scale. See the paper for the complete evaluation and limitations.

## Checkpoints

Trained model weights and medical image volumes are not included in this repository. Reproducing inference results requires the corresponding trained checkpoints and datasets.

## Citation

If you use this repository or build upon this work, please cite:

```bibtex
@article{monshi2026readct,
  author  = {Monshi, Maram Mahmoud A. and Monshi, Fahad Mahmoud},
  title   = {{ReadCT}: Parameter-Efficient {3D} Chest {CT}
             Findings Generation Using Low-Rank Adaptation},
  journal = {Current Medical Imaging},
  year    = {2026},
  volume  = {22},
  doi     = {10.2174/0115734056498625261015050759},
  url     = {https://doi.org/10.2174/0115734056498625261015050759}
}
```

Citation metadata is also available in [`CITATION.cff`](CITATION.cff).

## License

The ReadCT code is released under the [Apache 2.0 license](LICENSE). The datasets retain their own terms.

For research use only; not validated for clinical use.
