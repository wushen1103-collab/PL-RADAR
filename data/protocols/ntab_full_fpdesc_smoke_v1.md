# H59 official full-data fingerprint/descriptor smoke v1

Frozen on 2026-07-18 after H58 passed and before full NTAB preprocessing or
model training.  NTAB validation and test are explicitly development-only
because H57 opened their outcomes.  ChEMBL 37 outcomes remain sealed.

Use the official NTAB release code, all official equality-filtered training
rows, count ECFP4 (2048), the twelve official molecular properties, a learned
256-dimensional target embedding, target/endpoint biases, and the official
2048-wide two-layer head.  Seed is 42, batch size is 256, and the Noam-like
schedule is unchanged.  The only preprocessing deviation is to omit unused
Chemprop MolGraph materialization for this non-Chemprop branch.  The only
training callback deviation is removal of the plotting callback; no plot is
generated.

Protocol v1.1 amendment: the first official preprocessing run completed but
no model was instantiated or trained.  It exposed that 1,108,590 filtered
training rows become 879,951 after the official duplicate averaging.  The
original one-million threshold had incorrectly treated the pre-averaging
count as the post-averaging count.  Only that capacity threshold is corrected
to 850,000 below; data, features, model, seed, schedule, performance gates,
and ChEMBL 37 firewall are unchanged.

Stage 0 must retain at least 850,000 averaged training rows, at least
300,000 training molecules, all 22,302 validation rows before any legitimate
official duplicate/filter exclusions, exact target/OOV mappings, finite
features, and one finite forward/backward batch.  At most 64 CPU workers may
be used, leaving at least 320 logical CPUs idle during preprocessing.

Stage A trains five full-data epochs on a GPU that passes the repository
guard immediately before launch.  It authorizes continuation to the official
100-epoch budget only if best validation macro assay Pearson is at least 0.25,
training/validation losses are finite, and epochs 4--5 do not both regress
from the epoch-3 validation score.  After Stage A, opened NTAB test metrics
may diagnose whether the exact strong backbone closes H57's gap, but cannot
serve as confirmation.  No architecture, target mapping, endpoint rule,
novelty threshold, or source sampling is tuned in H59.
