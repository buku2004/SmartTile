from __future__ import annotations


def estimate_recovery_scenario(
    daily_production: int,
    defect_rate_percent: float,
    model_recall_percent: float,
    recoverable_fraction_percent: float,
    tile_mass_kg: float,
) -> dict[str, float]:
    """Scenario estimate only; not a measured factory or lifecycle result."""
    total_defectives = daily_production * defect_rate_percent / 100.0
    detected = total_defectives * model_recall_percent / 100.0
    routed_to_recovery = detected * recoverable_fraction_percent / 100.0
    recovered_mass = routed_to_recovery * tile_mass_kg
    return {
        "estimated_defective_tiles": total_defectives,
        "estimated_detected_tiles": detected,
        "estimated_tiles_routed_to_recovery": routed_to_recovery,
        "estimated_recovered_mass_kg": recovered_mass,
    }
