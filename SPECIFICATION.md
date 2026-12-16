# ORACLE-CT Technical Specification

## 1. Organ-Routed Spatial Token Aggregation
Given spatial token activations $F \in \mathbb{R}^{B \times C \times D' \times H' \times W'}$ from a 3D foundation model (`Pillar-0`: $C=1152, 64^3$; `Merlin`/`ResNet3D`) or 2.5D tri-slice encoder (`DINOv3`: $C=384/768$), and downsampled organ support masks $M_{d} \in [0, 1]^{B \times 1 \times D' \times H' \times W'}$ defined in `DISEASE_ORGAN_MAP.md`:
- **Single-Organ Mode:** Pools tokens strictly over dilated target organ support (e.g., `liver` for hepatomegaly, `aorta` for AAA).
- **Union Mode:** Pools over multi-structure anatomical complexes (e.g., `liver ∪ gallbladder ∪ pancreas` for biliary ductal dilation).
- **Comparative Mode:** Pools primary and reference organs separately (e.g., `liver` vs. `spleen` for hepatic steatosis) and concatenates representations before classification.

## 2. Pillar-0 Integration Contract
- Input volume: 11 anatomical HU windows at $384 \times 384 \times 384$ (`apply_pillar_windows` in `datamodules/pillar_dataset.py` via `RAVE`).
- Backbone: `MultimodalAtlas` (`vendors/pillar-finetune`), offline-resolved via `PILLAR0_LOCAL_DIR` or `YalaLab/Pillar0-AbdomenCT`.
