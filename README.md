# DAAS: Dynamic Anomaly-Aware Segmentation

This repository contains the official source code for **DAAS: Dynamic Anomaly-Aware Segmentation**, a CLIP-based framework for industrial defect detection and segmentation.

DAAS introduces a **training-only Post-VCP module** to improve fine-grained text-visual alignment during training. During testing, Post-VCP is disabled, and the model uses the static CLIP/KBA-based inference path.

![DAAS framework](images/architecture.png)

## Environment

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate DAAS
```

Or install dependencies with pip:

```bash
pip install -r requirements.txt
```

If your CUDA version requires a specific PyTorch build, please install `torch` and `torchvision` from the official PyTorch website first, then install the remaining packages.

## Dataset Preparation

Please organize the datasets under `data/` as follows:

```text
data/
├── mvtec/
│   └── meta.json
├── visa/
│   ├── meta.json
│   └── meta_wo_md.json
├── mpdd/
│   └── meta.json
├── MAD_Real/
│   └── meta.json
└── MAD_Sim/
    └── meta.json
```

For VisA multi-type anomaly segmentation, please use the extended VisA annotations with per-defect masks: <https://huggingface.co/datasets/zhKingg/VisA_Extended/>.

Datasets, checkpoints, experiment logs, and generated visualizations are not included in this source release. Please place them locally and specify their paths through command-line arguments.

## Training

The training defaults are `--post_vcp_lr_scale 0.01`, `--fusion_alpha 0.4`,
and `--seed 41`. The adapter learning rate remains `0.001`.
Use the source-specific settings below to reproduce the main paper configurations;
the same settings apply to binary ZSAD and MTAS.

| Training source | `--post_vcp_lr_scale` | `--fusion_alpha` |
| --- | ---: | ---: |
| MVTec-AD | 0.005 | 0.4 |
| VisA | 0.01 | 0.4 |
| MPDD | 0.05 | 0.4 |

Example: train DAAS on MVTec-AD.

```bash
python train.py \
  --dataset mvtec \
  --train_data_path ./data/mvtec \
  --save_path ./exps/mvtec_with_postvcp \
  --pretrained openai \
  --post_vcp_lr_scale 0.005 \
  --fusion_alpha 0.4 \
  --seed 41
```

The checkpoint will be saved as `epoch_*.pth` under `--save_path`. The saved checkpoint contains both `trainable_linearlayer` and `post_vcp`. During testing, only `trainable_linearlayer` is loaded because Post-VCP is used only during training.

Supported training datasets:

```text
mvtec, visa, mpdd
```

## Binary Anomaly Detection and Segmentation Testing

Example: test a checkpoint trained on MVTec-AD and evaluated on VisA.

```bash
python test.py \
  --dataset visa \
  --data_path ./data/visa \
  --save_path ./results/mvtec_to_visa_binary/zero_shot \
  --checkpoint_path ./exps/mvtec_with_postvcp/epoch_10.pth \
  --pretrained openai \
  --mode zero_shot \
  --seed 41
```

## Multi-type Anomaly Segmentation Testing

Example: test multi-type anomaly segmentation on VisA.

```bash
python test_multi_defect.py \
  --dataset visa \
  --data_path ./data/visa \
  --save_path ./results/mvtec_to_visa_mtas/zero_shot \
  --checkpoint_path ./exps/mvtec_with_postvcp/epoch_10.pth \
  --pretrained openai \
  --mode zero_shot \
  --seed 41
```

## Notes

- Use `--pretrained openai` to match the paper setting.
- Training and evaluation default to seed 41. For separate manual runs, set `--seed` explicitly.
- Post-VCP is a training-only module and should not be enabled during testing.
- Multi-type testing computes metrics without exporting heatmap overlays, matching the original evaluation script.
- Checkpoint paths in the commands are examples; replace them with your released or locally trained checkpoint path.

## License and Third-party Code

This repository is released under the license included in `LICENSE`. Some components are based on or bundled from public research codebases, including OpenCLIP and baseline/evaluation utilities released under their original licenses. The corresponding copyright notices and license information are retained in the source files and in `3rd-party-licenses.txt`.
