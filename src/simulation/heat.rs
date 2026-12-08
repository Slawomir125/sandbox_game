//! Physical formulas for heat diffusion and simplified combustion, separated
//! from the data structure (world::grid::Grid), following the suggested project
//! structure (specification, section 12).

/// Cell size in metres, used for heat diffusion conversions.
/// 5 cm: a sensible scale for a tabletop device (e.g. a still). At this value
/// the explicit diffusion scheme is stable for dt=1/60s for all materials in the
/// database with a large margin (even for air, which has the highest thermal
/// diffusivity of the current materials), checked separately with the stability
/// criterion dt ≤ dx²/(4α); the margin is about 1000×, so no substepping is
/// needed for now (see SIM_HZ / accumulator in main.rs, ready to enable if this
/// changes when coupled with the rest of the physics).
pub const CELL_SIZE_M: f32 = 0.05;


/// Radiation range in cells (previously only 1: the direct neighbour). Real
/// radiation acts at a distance, with intensity falling as 1/r² (inverse square
/// law); without it fire could never "jump" even a small air gap, because hot
/// air rises (buoyancy) faster than it can conduct heat to the next cell.
/// 8 cells × 5cm = 40cm, a sensible range for a tabletop device. We do not
/// model occlusion (line of sight): a deliberate simplification to avoid
/// expensive raycasting; a wall directly between source and target does not
/// block the heat.
pub const RADIATION_MAX_RANGE_CELLS: i32 = 8;

/// Temperature threshold above which the radiation model activates.
pub const RADIATION_THRESHOLD_K: f32 = 900.0;
pub const RADIATION_EMISSIVITY: f32 = 0.9;
pub const SIGMA: f32 = 5.67e-8;


/// Approximate adiabatic flame temperature of wood (real order of magnitude: a
/// diffusion flame of wood is about 1000-1500K, the steady state where the heat
/// release rate balances the loss rate). This is NOT an arbitrary "game trick":
/// in reality most of the combustion energy escapes as radiation/rising hot
/// exhaust anyway (not yet modelled separately), so the real flame temperature
/// does not exceed this order of magnitude even with a fully computed energy
/// balance.
/// Harmonic mean of the thermal conductivity of two neighbouring cells.
pub fn harmonic_mean(k1: f32, k2: f32) -> f32 {
    if k1 + k2 <= f32::EPSILON {
        0.0
    } else {
        2.0 * k1 * k2 / (k1 + k2)
    }
}

/// Default flame temperature; the player can change it with a slider.
/// Real range of flames: 600K (smouldering wood) to ~3500K (acetylene).
pub const DEFAULT_FLAME_TARGET_TEMP_K: f32 = 1200.0;

pub fn apply_combustion_heating(current: f32, delta_t_from_energy: f32, flame_target: f32) -> f32 {
    (current + delta_t_from_energy.max(0.0)).min(flame_target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_mean_of_equal_conductivities_is_that_conductivity() {
        assert!((harmonic_mean(0.6, 0.6) - 0.6).abs() < 1e-6);
    }

    #[test]
    fn harmonic_mean_is_dominated_by_the_smaller_conductivity() {
        // Good conductor/insulator boundary: the result is closer to the insulator than
        // the arithmetic mean, which is how real thermal resistance in series behaves.
        let hm = harmonic_mean(0.026, 2.8); // powietrze vs granit
        assert!(hm < (0.026 + 2.8) / 2.0);
        assert!(hm < 0.1);
    }

    #[test]
    fn combustion_heating_does_not_overshoot_flame_target() {
        let mut t = 293.15;
        for _ in 0..1000 {
            t = apply_combustion_heating(t, 500.0, DEFAULT_FLAME_TARGET_TEMP_K);
        }
        assert!((t - DEFAULT_FLAME_TARGET_TEMP_K).abs() < 1e-3);
    }

    #[test]
    fn combustion_heating_uses_the_real_energy_delta_below_the_cap() {
        let t = apply_combustion_heating(293.15, 10.0, DEFAULT_FLAME_TARGET_TEMP_K);
        assert!((t - 303.15).abs() < 1e-3, "poniżej progu powinno dodać dokładnie podane ΔT, wyszło {t}");
    }
}
