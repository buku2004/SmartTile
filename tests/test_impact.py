import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.impact import estimate_recovery_scenario


def test_impact_scenario_math():
    result = estimate_recovery_scenario(
        daily_production=10_000,
        defect_rate_percent=5,
        model_recall_percent=80,
        recoverable_fraction_percent=50,
        tile_mass_kg=2,
    )
    assert result["estimated_defective_tiles"] == 500
    assert result["estimated_detected_tiles"] == 400
    assert result["estimated_tiles_routed_to_recovery"] == 200
    assert result["estimated_recovered_mass_kg"] == 400
