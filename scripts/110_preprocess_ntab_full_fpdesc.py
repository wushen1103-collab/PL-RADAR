#!/usr/bin/env python3
"""Run official NTAB preprocessing while omitting unused Chemprop graphs."""

from __future__ import annotations

import ntab_baseline.chemprop_utils as chemprop_utils


def _unused_graph_placeholders(smiles_list: list[str], featurizer=None) -> list[None]:
    """Keep official compound indexing without spending on unused graph objects."""
    del featurizer
    return [None] * len(smiles_list)


chemprop_utils.precompute_molgraphs = _unused_graph_placeholders

from ntab_baseline.preprocess_training_data import main  # noqa: E402


if __name__ == "__main__":
    main()
