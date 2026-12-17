# ORACLE-CT: Organ-Routed Attention for 3D CT Disease Classification

Official implementation and **Live Paper** benchmark suite for **ORACLE-CT**, demonstrating that grounding spatial token/voxel pooling in anatomical organ support consistently elevates 30-disease CT diagnostic accuracy across four diverse 2.5D and 3D backbones (**Pillar-0**, **DINOv3**, **Merlin-I3D**, and **ResNet3D**).

- **Pretrained Weights (`13` models in `safetensors`):** [`mitra-research/oracle-ct`](https://huggingface.co/mitra-research/oracle-ct)
- **Interactive Demo:** [`spaces/mitra-research/oracle-ct`](https://huggingface.co/spaces/mitra-research/oracle-ct)
- **Segmentation Backend (Published Live Paper):** TotalSegmentator v2 (`total` + `body` + `kidney_cysts` packed into `20` canonical organ & cavity support channels).

---

## Verified MERLIN Live Paper Benchmark (`n = 5,082` Official Test Split)

Split file `splits/test_ids.txt` SHA-256: `65c040c828c0008f6902496e30da63a9588a62cc2cd6eef6d0a89fce495c84b2`

| Backbone | HuggingFace Variant | Architecture Class | Organ Masks | Val Macro-AUROC (`n = 5,018`) | Test Macro-AUROC (`n = 5,082`) | Gain vs. GAP (Test) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Pillar-0** (`384³`, 11-window) | **`pillar-masked-attn-scalar`** | `OracleCT_Pillar_MaskedAttnScalar` | Yes (+ scalars) | `0.8628` | **`0.8579`** | **`+5.76` pts** |
| **Pillar-0** (`384³`, 11-window) | **`pillar-masked-attn`** | `OracleCT_Pillar_MaskedAttn` | Yes | `0.8627` | **`0.8578`** | **`+5.75` pts** |
| **Pillar-0** (`384³`, 11-window) | `pillar-unary-attn` | `OracleCT_Pillar_UnaryAttnPool` | No | `0.8528` | `0.8473` | `+4.70` pts |
| **Pillar-0** (`384³`, 11-window) | `pillar-gap` | `OracleCT_Pillar_GAP` | No | `0.8078` | `0.8003` | — |
| **DINOv3** (`ViT-B/16`, 2.5D) | **`dinov3-masked-attn`** | `OracleCT_DINOv3_MaskedUnaryAttn` | Yes | **`0.8642`** | **`0.8576`** | **`+1.96` pts** |
| **DINOv3** (`ViT-B/16`, 2.5D) | `dinov3-masked-attn-scalar` | `OracleCT_DINOv3_MaskedUnaryAttnScalar` | Yes (+ scalars) | `0.8607` | `0.8551` | `+1.71` pts |
| **DINOv3** (`ViT-B/16`, 2.5D) | `dinov3-unary-attn` | `OracleCT_DINOv3_UnaryAttnPool` | No | `0.8496` | `0.8428` | `+0.48` pts |
| **DINOv3** (`ViT-B/16`, 2.5D) | `dinov3-gap` | `OracleCT_DINOv3_GAP` | No | `0.8477` | `0.8380` | — |
| **Merlin-I3D** (`ResNet152`) | **`merlin-masked-attn`** | `OracleCT_Merlin_MaskedUnaryAttn` | Yes | `0.8601` | **`0.8541`** | **`+3.12` pts** |
| **Merlin-I3D** (`ResNet152`) | `merlin-unary-attn` | `OracleCT_Merlin_UnaryAttnPool` | No | `0.8419` | `0.8351` | `+1.22` pts |
| **Merlin-I3D** (`ResNet152`) | `merlin-gap` | `OracleCT_Merlin_GAP` | No | `0.8338` | `0.8229` | — |
| **ResNet3D** (`I3ResNet`) | **`resnet3d-masked-attn`** | `OracleCT_ResNet3D_MaskedUnaryAttn` | Yes | `0.8545` | **`0.8482`** | **`+1.94` pts** |
| **ResNet3D** (`I3ResNet`) | `resnet3d-gap` | `OracleCT_ResNet3D_GAP` | No | `0.8356` | `0.8288` | — |

---

## Repository Structure

```text
oracle-ct/
├── pyproject.toml                  # Installable package (`pip install -e .`)
├── CITATION.cff                    # Citation metadata
├── mitra.yaml                      # MITRA v1.2 scientific contract
├── configs/model_registry.yaml     # Canonical 13-variant HuggingFace Hub registry
├── splits/                         # Official MERLIN train (15,175) / val (5,018) / test (5,082) IDs
├── src/oracle_ct/
│   ├── configs/                    # Hydra configs + 30-disease anatomical routing definitions
│   ├── datamodules/                # 20-organ NIfTI packer, RAVE 11-window 384³ loader & collate
│   ├── models/                     # DINOv3, Pillar-0, Merlin-I3D & ResNet3D architectures
│   ├── hub.py                      # HuggingFace Hub & local safetensors model loader
│   ├── train.py                    # Multi-GPU DDP training entrypoint
│   └── inference.py                # Cohort DDP inference & AUROC evaluator
├── scripts/
│   ├── infer.py                    # Single-CT (with or without masks) & single-pack inference CLI
│   ├── verify_live_paper.py        # 1-command MERLIN n=5,082 cryptographic benchmark verifier
│   ├── prepack.py                  # Parallel NIfTI -> 224x224x160 20-organ .pt packer
│   ├── repack_pillar384.py         # Parallel NIfTI -> 384³ RAVE LZ4 packer for Pillar-0
│   └── push_to_hub.py              # Stage & publish clean safetensors to HuggingFace Hub
└── tests/                          # Contract & strict=True checkpoint loading unit tests
```

---

## Installation & Quickstart

```bash
pip install -e .
```

### 1. Single-Scan Inference (Mask-Free or Organ-Masked)
```bash
# Mask-free CT-only inference
python scripts/infer.py --ct scan.nii.gz --variant dinov3-gap --output preds.csv

# Organ-masked attention with automatic real-time TotalSegmentator segmentation
python scripts/infer.py --ct scan.nii.gz --variant pillar-masked-attn --auto-segment --output preds.csv

# Organ-masked attention with precomputed TotalSegmentator masks (DINOv3, Pillar-0, Merlin-I3D, or ResNet3D)
python scripts/infer.py \
  --ct scan.nii.gz \
  --seg totalseg_multilabel.nii.gz \
  --body body.nii.gz \
  --variant dinov3-masked-attn \
  --output preds.csv
```

### 2. Python API
```python
from oracle_ct import load_pretrained, list_available_models, predict_single_ct

print(list_available_models())
model, cfg = load_pretrained("dinov3-masked-attn", repo_id="mitra-research/oracle-ct", device="cuda")
```

### 3. Reproduce the Published MERLIN Live Paper Benchmark (`n = 5,082`)
```bash
# 1. Prepack MERLIN test NIfTIs + TotalSegmentator masks once
python scripts/prepack.py \
  --image_root /path/to/merlin_data \
  --seg_root /path/to/segmentation/total \
  --body_mask_root /path/to/segmentation/body \
  --kidney_cyst_root /path/to/segmentation/kidney_cysts \
  --output_root ./packs \
  --ids_file splits/test_ids.txt

# 2. Verify any variant cryptographically against splits/test_ids.txt
python scripts/verify_live_paper.py \
  --variant dinov3-masked-attn \
  --pack-root ./packs \
  --labels-csv /path/to/zero_shot_findings_disease_cls.csv \
  --nproc-per-node 4
```
