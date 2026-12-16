# ORACLE-CT: Organ-Aware Attention & Anatomically Informed Feature Aggregation

Official repository for **ORACLE-CT**, routing 3D and 2.5D CT foundation model representations (**Pillar-0**, **DINOv3**, **Merlin I3D**, and **ResNet3D**) through disease-specific single, union, and comparative anatomical organ masks across **MERLIN** (`n = 5,082` test), **Duke** (`n = 2,000` external), and **AMOS** (`n = 1,107` external).

---

## Repository Architecture

```text
oracle-ct/
├── pyproject.toml               # Installable MITRA SDK package (`pip install -e .`)
├── mitra.yaml                   # MITRA v1.2 project contract
├── PROJECT_STATE.md             # Verified multi-backbone benchmark ledger
├── SPECIFICATION.md             # Organ-routed 3D/2.5D pooling specification
├── SECURITY.md                  # Zero-PHI & split-hygiene policy
├── DISEASE_ORGAN_MAP.md         # Canonical 30-disease -> organ routing specification
├── configs/model_registry.yaml  # HuggingFace Hub (`lavsendahal/oracle-ct`) & local weight registry
├── src/oracle_ct/
│   ├── models/                  # DINOv3, Pillar-0 (`MultimodalAtlas`), Merlin-I3D & ResNet3D
│   ├── datamodules/             # Tri-slice & 384^3 11-window RAVE (`rve`) Pillar datasets
│   ├── configs/                 # Hydra dataset/experiment configs & disease mappings
│   ├── hub.py                   # HuggingFace Hub & local `safetensors` model loader
│   ├── train.py                 # Multi-GPU DDP Hydra training entrypoint
│   └── inference.py             # Evaluation & inference entrypoint
├── scripts/                     # CLI utilities (`push_to_hub.py`, `prepack.py`, `repack_pillar384.py`)
├── slurm/                       # Cluster Slurm scripts
├── tests/                       # Automated Pillar + DINOv3 + checkpoint tests
├── vendors/                     # (Gitignored) Local `pillar-finetune` & `rave` dependencies
└── paper/                       # (Gitignored; synced to Google Drive) Attention-map & figure scripts
```

## Quickstart

```bash
pip install -e .

# Stage or push all 13 DINOv3 / Pillar-0 / Merlin / ResNet3D checkpoints to HuggingFace Hub
python scripts/push_to_hub.py --export-dir /scratch/railabs/ld258/hf_releases/oracle-ct
```
