# ORACLE-CT Living Project State

## 1. Unified Multi-Backbone Architecture & HuggingFace Release
- **Package:** `oracle-ct` (`src/oracle_ct/`) supporting **Pillar-0** (`YalaLab/Pillar0-AbdomenCT`, 384³ 11-window 3D tokens), **DINOv3** (2.5D tri-slice tokens), **Merlin-I3D**, and **ResNet3D**.
- **HuggingFace Release Bundle (`lavsendahal/oracle-ct`):** Staged at `/scratch/railabs/ld258/hf_releases/oracle-ct` as clean `model.safetensors` + `config.json` bundles.

## 2. Verified MERLIN 30-Disease Macro-AUROC Across Backbones

| Backbone | GAP Baseline | Global Unary Attn | **ORACLE-CT Organ-Masked Attn** | Organ-Masked + Scalar |
| :--- | :---: | :---: | :---: | :---: |
| **DINOv3 ViT** | `0.8477` | `0.8496` | **`0.8642`** | `0.8607` |
| **Pillar-0 (384³ 3D)** | `0.8078` | `0.8528` | **`0.8627`** | **`0.8628`** |
| **Merlin I3D-ResNet** | `0.8338` | `0.8419` | **`0.8601`** | — |
| **ResNet3D** | `0.8356` | `0.8345` | **`0.8545`** | `0.8474` |
