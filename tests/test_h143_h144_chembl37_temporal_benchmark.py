from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_h143_prediction_lock_forbids_outcomes_and_quarantines_probe_rows() -> None:
    protocol = (ROOT / "data/protocols/chembl37_temporal_prediction_lock_v1.md").read_text(encoding="utf-8")
    script = (ROOT / "scripts/143_lock_chembl37_temporal_predictions.py").read_text(encoding="utf-8")
    assert "29072045" in protocol and "pre-lock API mechanics probe" in protocol
    assert "FORBIDDEN_METADATA_KEYS" in script
    assert '"outcome_read_count": 0' in script
    assert '"chembl37_outcome_read_count": 0' in script
    assert "prelock_outcome_preview_excluded_activity_ids" in script
    assert "No plots were generated" in protocol


def test_h144_requires_prediction_lock_hash_before_outcome_read() -> None:
    protocol = (ROOT / "data/protocols/chembl37_temporal_negative_transfer_benchmark_v1.md").read_text(encoding="utf-8")
    script = (ROOT / "scripts/144_evaluate_chembl37_temporal_benchmark.py").read_text(encoding="utf-8")
    assert "prediction SHA256 still matches" in protocol
    assert "prediction lock SHA mismatch; refusing outcome read" in script
    assert "fetch_outcomes" in script
    assert "material_harm" in script
    assert '"plots_generated": 0' in script
