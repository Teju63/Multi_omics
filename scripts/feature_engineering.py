"""
feature_engineering.py  — Phase 3
===================================
Simple utilities that convert the preprocessed datasets into
numeric feature vectors suitable for modelling.  This script
implements the "feature engineering" layer described in the
project plan:

    * genomic embeddings (k-mer + toy transformer)
    * proteomic structural descriptors (PDB summaries)
    * environmental vectors (already normalised)
    * fused feature matrix combining all three modalities

The outputs are placed under `data/processed/` for downstream
modules to consume.  No training is performed in this script;
models are left to later phases.

Usage:
    python scripts/feature_engineering.py

Requirements:
    - Python 3.8+
    - pandas, numpy, biopython, torch (for the toy transformer)

"""

import pathlib
import re
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.PDB import PDBParser
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # transformer functionality will be skipped if torch is missing
    print("Warning: PyTorch not installed. Transformer embeddings will not be computed.")

# ── paths ─────────────────────────────────────────────────────
BASE   = pathlib.Path(__file__).resolve().parent.parent
RAW_G  = BASE / "data" / "raw"        / "genomic"
PROC_G = BASE / "data" / "processed"  / "genomic"
PROC_P = BASE / "data" / "processed"  / "proteomic"
PROC_E = BASE / "data" / "processed"  / "environmental"

OUT_DIR = BASE / "data" / "processed" / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── genomic utilities ─────────────────────────────────────────
BASE_ALPHABET = ['A','C','G','T']
BASE_TO_IDX   = {b:i for i,b in enumerate(BASE_ALPHABET)}


def compute_kmer_freq(fasta_path: pathlib.Path, k: int = 6) -> pd.DataFrame:
    """Return a 1-row DataFrame whose columns are all observed k-mers
    and whose values are the normalized frequencies (summing to one).
    """
    seq = ""
    for rec in SeqIO.parse(str(fasta_path), "fasta"):
        seq += str(rec.seq).upper()
    seq = re.sub(r'[^ACGT]', '', seq)
    counts = {}
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i+k]
        counts[kmer] = counts.get(kmer, 0) + 1
    total = float(sum(counts.values())) or 1.0
    for kmer in counts:
        counts[kmer] /= total
    df = pd.DataFrame([counts])
    df = df.fillna(0.0)
    return df


if TORCH_AVAILABLE:
    class SimpleGenomicTransformer(nn.Module):
        """Toy transformer encoder that ingests a sequence of base tokens
        and returns a fixed-length embedding.  Only used to create a
        deterministic embedding; no training is performed here.
        """
        def __init__(self, vocab_size: int = 4, emb_dim: int = 64,
                     nhead: int = 4, nlayers: int = 2, out_dim: int = 128):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, emb_dim)
            encoder_layer = nn.TransformerEncoderLayer(d_model=emb_dim,
                                                       nhead=nhead)
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
            self.fc = nn.Linear(emb_dim, out_dim)

        def forward(self, x):
            # x: seq_len x batch
            emb = self.embedding(x)            # seq_len x batch x emb_dim
            out = self.encoder(emb)           # same shape
            out = out.mean(dim=0)             # mean over seq_len -> batch x emb_dim
            return self.fc(out)               # batch x out_dim


def compute_transformer_embedding(fasta_path: pathlib.Path,
                                  model: 'nn.Module' = None) -> np.ndarray:
    """Generate a 1×D embedding for the first record in the FASTA.
    If torchte not available returns a zero vector of length 128.
    If no model is supplied we instantiate and use a randomly
    initialised SimpleGenomicTransformer (if torch is available).
    """
    if not TORCH_AVAILABLE:
        # fallback: zero vector
        return np.zeros((128,))

    if model is None:
        model = SimpleGenomicTransformer()
    model.eval()

    record = next(SeqIO.parse(str(fasta_path), "fasta"))
    seq = str(record.seq).upper()
    seq = re.sub(r'[^ACGT]', '', seq)
    tokens = [BASE_TO_IDX[b] for b in seq if b in BASE_TO_IDX]
    if not tokens:
        return np.zeros((model.fc.out_features,))
    tensor = torch.tensor(tokens, dtype=torch.long).unsqueeze(1)  # seq_len x 1
    with torch.no_grad():
        emb = model(tensor)  # 1 x out_dim
    return emb.squeeze(0).numpy()


# ── proteomic utilities ───────────────────────────────────────
def summarize_pdb(pdb_path: pathlib.Path) -> dict:
    """Extract simple structural features from a PDB file."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure(pdb_path.stem, str(pdb_path))
    n_chains = len(list(struct.get_chains()))
    n_residues = sum(1 for r in struct.get_residues()
                     if r.get_id()[0] == ' ')
    return {"pdb_file": pdb_path.name,
            "n_chains": n_chains,
            "n_residues": n_residues}


# ── fusion utility ───────────────────────────────────────────
def fuse_features(genomic_emb: np.ndarray,
                   proteomic_df: pd.DataFrame,
                   environmental_df: pd.DataFrame) -> pd.DataFrame:
    """Concatenate modality feature vectors into one DataFrame.
    Currently genomic embedding is replicated for each proteomic row
    (since proteomic data is not sample-specific).  In a real
    dataset this function would align on patient/sample IDs.
    """
    # Convert genomic vector to DataFrame
    gdf = pd.DataFrame([genomic_emb],
                       columns=[f"genomic_{i}" for i in range(len(genomic_emb))])

    # Proteomic features already numeric
    pdat = proteomic_df.copy()
    # drop text columns if present
    pdat = pdat.select_dtypes(include=[np.number])

    # Environmental features likewise
    edat = environmental_df.copy()
    edat = edat.select_dtypes(include=[np.number])

    # simple example: cartesian product
    fused = pd.concat([gdf] * len(pdat), ignore_index=True)
    fused = pd.concat([fused, pdat.reset_index(drop=True)], axis=1)
    # append environmental summary (mean values) to every row
    env_mean = edat.mean(axis=0).to_frame().T.reset_index(drop=True)
    env_rep = pd.concat([env_mean] * len(fused), ignore_index=True)
    fused = pd.concat([fused, env_rep], axis=1)
    return fused


# ── main script ──────────────────────────────────────────────

def main():
    print("Starting feature engineering...")

    # genomic embedding
    fasta = RAW_G / "sequence.fasta"
    if not fasta.exists():
        raise FileNotFoundError(f"Missing genomic FASTA: {fasta}")
    print(" computing genomic k-mer frequencies (k=6)")
    kmer_df = compute_kmer_freq(fasta, k=6)
    kmer_df.to_csv(OUT_DIR / "genomic_kmers.csv", index=False)
    print(" saved k-mer frequencies to data/processed/features/genomic_kmers.csv")

    print(" computing transformer embedding (128-d)")
    emb = compute_transformer_embedding(fasta)
    np.save(OUT_DIR / "genomic_embedding.npy", emb)
    print(" saved embedding to data/processed/features/genomic_embedding.npy")

    # proteomic structural summaries
    pdb_dir = BASE / "proteomic" / "structures"
    summaries = []
    for pdb in pdb_dir.glob("*.pdb"):
        summaries.append(summarize_pdb(pdb))
    struct_df = pd.DataFrame(summaries)
    struct_df.to_csv(OUT_DIR / "proteomic_structures.csv", index=False)
    print(" saved proteomic structural summaries")

    # environmental features already exist
    env_file = PROC_E / "env_features.csv"
    env_df   = pd.read_csv(env_file)
    print(f" environmental data shape {env_df.shape}")
    env_df.to_csv(OUT_DIR / "environmental_features.csv", index=False)

    # load proteomic features (original) and augment with structure if needed
    prot_file = PROC_P / "proteomic_features.csv"
    prot_df   = pd.read_csv(prot_file)
    print(f" proteomic data shape {prot_df.shape}")
    # merge structural info by matching PDB name (simple heuristics)
    if 'pdb_file' in struct_df.columns:
        # attach to first N rows (files are few); for demo just store at top
        prot_df = pd.concat([prot_df, struct_df.reindex(prot_df.index)], axis=1)
    prot_df.to_csv(OUT_DIR / "proteomic_features_augmented.csv", index=False)
    print(" saved augmented proteomic features")

    # fuse everything into one matrix (naive example)
    fused = fuse_features(emb, prot_df, env_df)
    fused.to_csv(OUT_DIR / "fused_features.csv", index=False)
    print(" saved fused feature matrix (example) to data/processed/features/fused_features.csv")

    print("Feature engineering complete.")


if __name__ == "__main__":
    main()
