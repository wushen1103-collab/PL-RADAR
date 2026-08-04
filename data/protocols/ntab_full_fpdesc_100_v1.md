# H60 official 100-epoch full fingerprint/descriptor development v1

Frozen on 2026-07-18 after H59 passed its five-epoch gate and before this
training launch.  This is a clean, from-scratch seed-42 run because the H59
five-epoch Noam-like schedule used a different cooldown horizon and cannot be
resumed as an exact 100-epoch replay.

All data, count ECFP4 and twelve-property features, target/OOV mappings,
2048-wide head, 256-dimensional target embedding, biases, batch size, and
optimizer settings are identical to H59.  Only `max_epochs` and the output
directory change.  The official best-validation checkpoint is selected.  A
policy-free GPU must be chosen by the repository guard immediately before
launch; plotting remains disabled.

H60 is an opened-NTAB development gate, not confirmation.  It passes if all
100 epochs are finite, best validation macro assay Pearson is at least 0.32,
and the selected checkpoint reaches at least 0.28 overall and 0.13 in the
sub-0.35 novelty tier on the opened NTAB test.  These test thresholds are
anchored to the released fingerprint/descriptor control (0.27464 overall,
0.14315 hardest) and are used only to decide whether the full official
backbone is strong enough for a target-aware source-selection successor.
ChEMBL 37 outcomes remain sealed, and no H60 metric can be called prospective
or SOTA evidence.
