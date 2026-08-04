from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_h145_protocol_covers_p0_reviewer_audits_without_tuning() -> None:
    protocol = (ROOT / "data/protocols/bib_ntab_p0_robustness_suite_v1.md").read_text(encoding="utf-8")
    assert "threshold sensitivity" in protocol
    assert "null permutation" in protocol
    assert "Assay-size sensitivity" in protocol
    assert "Data-quality subset sensitivity" in protocol
    assert "Decision-oriented metrics" in protocol
    assert "without training, retuning, threshold search" in protocol


def test_h145_script_has_no_plotting_and_no_chembl37_outcome_read() -> None:
    script = (ROOT / "scripts/145_build_bib_ntab_p0_robustness_suite.py").read_text(encoding="utf-8")
    assert "matplotlib" not in script
    assert "seaborn" not in script
    assert '"chembl37_outcome_read_count": 0' in script
    assert '"plots_generated": 0' in script
    assert "PEARSON_THRESHOLDS" in script and "MAE_THRESHOLDS" in script
