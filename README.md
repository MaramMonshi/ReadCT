# ReadCT

ReadCT generates the Findings section of radiology reports from 3D chest CT volumes. The model combines a 3D CNN encoder, a PixelShuffle visual connector, a Transformer encoder, an LSTM decoder, and LoRA.

Paper: [ReadCT: Parameter-Efficient 3D Chest CT Findings Generation using Low-Rank Adaptation](https://doi.org/10.2174/0115734056498625261015050759), *Current Medical Imaging* (2026).

## Code

- `src/`: model, dataset loader, splitting, and training
- `process/`: CT-RATE and BIMCV-R dataset preparation
- `inference/`: evaluation and additional analysis
- `experiments/`: reduced-budget ablation
- `tokenizer/`: BPE vocabulary and merges

## Datasets

- [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE): training and evaluation (3,039 held-out CT volumes)
- [BIMCV-R](https://huggingface.co/datasets/cyd0806/BIMCV-R): external evaluation (1,515 studies)

Datasets and model checkpoints are not included. Dataset access is subject to the original providers' terms.

## Installation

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

The implementation uses patient-level splitting (`CaseID`, seed 42), a 10,000-token BPE tokenizer, and LoRA with rank 8 and alpha 16. The source applies Kornia 3D affine augmentation; the paper describes depth flips and 90° rotations.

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

Results are reported on a 0–100 scale. See the paper for the complete evaluation and limitations. ReadCT is intended for research, not clinical decision-making.

## Citation

See [`CITATION.cff`](CITATION.cff). Code is licensed under [Apache 2.0](LICENSE); dataset terms apply separately.
