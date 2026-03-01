# Phase 3 — Feature Engineering Log
## Quantum-AI Powered Multi-Omics Disease Insight Engine
**Institution:** M.S. Ramaiah Institute of Technology, Bangalore  
**Phase dates:** March 1, 2026  
**Status: ✅ Complete — basic feature vectors generated**

---

### Overview
Phase 3 transforms the cleaned numerical tables produced in Phase 2 into
machine-readable feature vectors.  The goal is to convert each modality into
fixed‑length numeric representations that downstream models (classical, deep
learning, or quantum) can ingest.

The following operations were implemented in `scripts/feature_engineering.py`:

1. **Genomic embedding**
   * k‑mer frequency vector (k=6) extracted from the H37Rv reference genome
   * toy Transformer encoder (optional, requires PyTorch); if torch is absent the
     embedding defaults to a 128‑dimensional zero vector (placeholder)
   * Output files: `genomic_kmers.csv`, `genomic_embedding.npy`

2. **Proteomic structural descriptors**
   * Parsed each PDB file in `proteomic/structures/` using Biopython's PDBParser
   * Computed simple counts: number of chains and number of residues
   * Augmented the existing physicochemical feature table with these columns
   * Output files: `proteomic_structures.csv`, `proteomic_features_augmented.csv`

3. **Environmental features**
   * Loaded previously normalised city‑year table (`env_features.csv`)
   * Copied to feature directory for consistency (`environmental_features.csv`)

4. **Fusion (example implementation)**
   * Naively concatenated the genomic embedding, proteomic features and the
     mean environmental vector to produce a single `fused_features.csv`
   * This demonstrates how modalities can be combined; more sophisticated
     patient‑level joins belong in Phase 5.

---

### Data Products
The directory `data/processed/features/` now contains:
```
environmental_features.csv         # environmental numeric vectors
fused_features.csv                # example multimodal fusion matrix
genomic_embedding.npy             # 128‑dim genomic embedding
genomic_kmers.csv                 # k‑mer frequency vector (1 row)
proteomic_features_augmented.csv  # original proteomic data + simple PDB stats
proteomic_structures.csv          # structural summary of KatG/InhA/Rv3804c
```

These files are lightweight (all < 1 MB) and can be version‑controlled
normally.

### Notes for teammates
- The transformer embedding code is a placeholder; installing PyTorch and
  training/loading a real model should be done in Phase 4.
- `fused_features.csv` performs a naive cartesian join.  Real patient‑level
  fusion will require a primary key linking genomics to environmental context.
- Additional feature engineering (k‑mer on patient genomes, protein surface
  areas from PDBs, time‑series features for weather) should be added downstream.

### Next steps
Phase 4 will focus on **genomic modelling** (training or loading a transformer
encoder and applying it to individual samples), along with preparation for
quantum feature selection.  Phase 5 will implement true multimodal fusion and
dimensionality reduction for quantum input.

---

**Commit:** Add feature_engineering.py and generated feature files
