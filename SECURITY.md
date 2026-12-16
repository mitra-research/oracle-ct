# Security & Zero-PHI Policy (`ORACLE-CT`)

1. **Zero PHI in Git or HuggingFace Releases:** Never commit patient DICOM/NIfTI volumes, RAVE `.tar.lz4` packs, clinical reports, or patient-level prediction CSVs.
2. **Inference-Only Safetensors:** HuggingFace releases strip optimizer states and cluster filesystem paths, exporting strictly `model.safetensors` and clean `config.json`.
3. **Manuscript Isolation:** `/paper/` and `/vendors/` are `.gitignore`-excluded from code Git.
