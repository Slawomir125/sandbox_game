//! Isentropic expansion of the gas in a cell within one pressure step.
//!
//! The solver computes the final pressure p from a volume balance: the cell's
//! gas expanded from p* to p occupies V·(p*/p)^{1/γ}, and the excess flows out
//! through the faces. Linearising at p* (tangent, −V/(γp*)) underestimates the
//! expansion when p*/p is large (a cell heated by constant-volume combustion,
//! a compressed pocket): the gas then left in its compressed state, the neighbour
//! got overpressure, and the compression wandered around the world as a pair of
//! cells (several bar next to vacuum) instead of dispersing. Therefore:
//! - compressibility comes from the secant through p* and the cell pressure from
//!   the previous solution (exact at both extremes: a closed cell stays at p*,
//!   and a cell heated at constant volume returns to its pre-heating pressure;
//!   for smooth changes it is the tangent as before),
//! - gas leaves the cell expanded to p (density × r^{1/γ}, energy × r,
//!   r = p/p*),
//!
//! The expansion work stays p·ΔV at the solution pressure: combustion heat added
//! in the step really is released during expansion (at ~constant pressure);
//! isentropic work from p* cooled the spark core below the reaction temperature
//! and the flame did not take off.

/// Range of r = p/p* (guard against p ≤ 0 from the linear solution).
const MIN_RATIO: f64 = 1e-3;
const MAX_RATIO: f64 = 1e3;

/// Relative pressure difference below which the secant = the tangent at p*.
const SECANT_EPS: f64 = 1e-3;

/// Range of p_g/p* in which the secant reference point is trustworthy
/// (outside it, e.g. a freshly opened cell with no previous solution: the
/// tangent).
const MAX_GUESS_RATIO: f64 = 20.0;

/// −d(V/V*)/dp: compressibility per unit gas volume [1/Pa], from the secant
/// through p* and `p_guess` of the curve V/V* = (p*/p)^{1/γ}.
pub fn compressibility(p_star: f64, p_guess: f64, gamma: f64) -> f64 {
    let ps = p_star.max(1.0);
    let ratio = p_guess / ps;
    if !(1.0 / MAX_GUESS_RATIO..=MAX_GUESS_RATIO).contains(&ratio) || (ratio - 1.0).abs() <= SECANT_EPS {
        return 1.0 / (gamma * ps);
    }
    ((1.0 / ratio).powf(1.0 / gamma) - 1.0) / (ps - p_guess)
}

/// Gas state factors after expansion from p* to p: density (r^{1/γ}) and
/// internal energy per volume (r), r = p/p*. For p = p* both equal 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Expansion {
    pub density: f32,
    pub energy: f32,
}

impl Expansion {
    pub const NONE: Expansion = Expansion { density: 1.0, energy: 1.0 };

    pub fn new(p_star: f64, p_new: f64, gamma: f64) -> Self {
        if p_star <= 0.0 {
            return Self::NONE;
        }
        let r = (p_new / p_star).clamp(MIN_RATIO, MAX_RATIO);
        Self { density: r.powf(1.0 / gamma) as f32, energy: r as f32 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secant_matches_tangent_for_small_steps_and_the_exact_volume_at_both_ends() {
        let g = 1.4;
        let tangent = 1.0 / (g * 2e5);
        assert!((compressibility(2e5, 2e5 * (1.0 + 1e-4), g) - tangent).abs() < 1e-6 * tangent);
        // Brak wiarygodnego punktu odniesienia (0, NaN, skrajny) — styczna.
        for pg in [0.0, f64::NAN, 1.0, 1e9] {
            assert_eq!(compressibility(2e5, pg, g), tangent);
        }
        // Secant through p* and p_g: the volume at p_g is exact.
        for (ps, pg) in [(8e5, 1e5), (1e5, 3e5), (5e5, 1.013e5)] {
            let c = compressibility(ps, pg, g);
            let exact = (ps / pg).powf(1.0 / g) - 1.0;
            assert!((c * (ps - pg) - exact).abs() < 1e-12, "{ps} → {pg}");
        }
    }

    #[test]
    fn expansion_is_isentropic() {
        let g = 1.4;
        let e = Expansion::new(8e5, 1e5, g);
        // ρ ∝ p^{1/γ}, E ∝ p.
        assert!((e.density as f64 - 0.125f64.powf(1.0 / g)).abs() < 1e-6);
        assert!((e.energy - 0.125).abs() < 1e-7);
        assert_eq!(Expansion::new(1e5, 1e5, g), Expansion::NONE);
        assert_eq!(Expansion::new(0.0, 1e5, g), Expansion::NONE);
    }
}
