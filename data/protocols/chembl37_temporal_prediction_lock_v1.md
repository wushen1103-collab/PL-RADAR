# H143 ChEMBL37 temporal prediction lock v1

Freeze date: 2026-07-29.

This protocol materializes ChEMBL37 release-delta predictions before reading
any ChEMBL37 outcome table. The input is the H58 metadata-only eligible set:
2025 document-year binding assays, standard type in IC50/Ki/Kd, equality
relations, non-null pChEMBL eligibility, assay confidence at least 8, and
single-protein targets.

Three activity IDs, 29072045, 29072046, and 29072047, are excluded from all
confirmatory ChEMBL37 tables because a pre-lock API mechanics probe exposed
their outcomes. The confirmatory benchmark therefore uses only the remaining
unseen-label rows.

The prediction lock freezes:

- H56 seed members 20260718/20260719/20260720 for the 256k and 768k target
  embedding recipes, replayed from saved bundles.
- H56 routing: use the 256k expert when the frozen ligand similarity tier is
  `val_sim_0.00_0.35`, otherwise use the 768k expert.
- H64 full-data checkpoints for seeds 42/43/44.
- H64 full-seed mean and primary arithmetic mean with H56.
- The H63-style fixed mean defined as the arithmetic mean of H64 seed42 and H56.
- Five-key identity: target, assay, ligand, endpoint, and split.
- The ChEMBL37 temporal split, computed by frozen Morgan Tanimoto similarity to
  ChEMBL36 pre-2022 molecules and mapped into the existing five novelty tiers.
- Target OOV mapping by metadata-only protein sequence similarity.
- Prediction, feature, target annotation, checkpoint, and bundle SHA256 hashes.

No pChEMBL value, standard value, relation, unit, activity comment, or endpoint
outcome field may be present in any H143 metadata response or input frame.
H143 writes predictions, hashes, target annotations, and ligand novelty only.

No plots were generated. H143 authorizes H144 to read outcomes only if every
integrity gate passes and the prediction SHA256 still matches the lock.
