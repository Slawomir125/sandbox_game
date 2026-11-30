//! Izentropowe rozprężenie gazu w komórce w jednym kroku ciśnienia.
//!
//! Solver liczy ciśnienie końcowe p z bilansu objętości: gaz komórki
//! rozprężony od p* do p zajmuje V·(p*/p)^{1/γ}, nadmiar wypływa ściankami.
//! Linearyzacja w p* (styczna, −V/(γp*)) zaniża rozprężanie, gdy p*/p jest
//! duże (komórka nagrzana spalaniem w stałej objętości, sprężona kieszeń):
//! gaz wypływał wtedy w stanie sprężonym, sąsiad dostawał nadciśnienie i
//! sprężenie wędrowało po świecie jako para komórek (kilka bar obok próżni),
//! zamiast się rozejść. Dlatego:
//! - ściśliwość z siecznej przez p* i ciśnienie komórki z poprzedniego
//!   rozwiązania (dokładna w obu skrajnościach: zamknięta komórka zostaje
//!   przy p*, a komórka nagrzana w stałej objętości wraca do ciśnienia
//!   sprzed nagrzania; przy płynnych zmianach — styczna jak dotąd),
//! - gaz opuszcza komórkę w stanie rozprężonym do p (gęstość × r^{1/γ},
//!   energia × r, r = p/p*),
//!
//! Praca rozprężania zostaje p·ΔV przy ciśnieniu z rozwiązania: ciepło
//! spalania dodane w kroku naprawdę uwalnia się w trakcie rozprężania (przy
//! ~stałym ciśnieniu); praca izentropowa od p* wychładzała jądro iskry poniżej
//! temperatury reakcji i płomień nie ruszał.

/// Zakres r = p/p* (ochrona przed p ≤ 0 z rozwiązania liniowego).
const MIN_RATIO: f64 = 1e-3;
const MAX_RATIO: f64 = 1e3;

/// Względna różnica ciśnień, poniżej której sieczna = styczna w p*.
const SECANT_EPS: f64 = 1e-3;

/// Zakres p_g/p*, w którym punkt odniesienia siecznej jest wiarygodny
/// (poza nim — np. komórka dopiero otwarta, bez poprzedniego rozwiązania —
/// styczna).
const MAX_GUESS_RATIO: f64 = 20.0;

/// −d(V/V*)/dp: ściśliwość na jednostkę objętości gazu [1/Pa], z siecznej
/// przez p* i `p_guess` krzywej V/V* = (p*/p)^{1/γ}.
pub fn compressibility(p_star: f64, p_guess: f64, gamma: f64) -> f64 {
    let ps = p_star.max(1.0);
    let ratio = p_guess / ps;
    if !(1.0 / MAX_GUESS_RATIO..=MAX_GUESS_RATIO).contains(&ratio) || (ratio - 1.0).abs() <= SECANT_EPS {
        return 1.0 / (gamma * ps);
    }
    ((1.0 / ratio).powf(1.0 / gamma) - 1.0) / (ps - p_guess)
}

/// Czynniki stanu gazu po rozprężeniu od p* do p: gęstość (r^{1/γ}) i
/// energia wewnętrzna na objętość (r), r = p/p*. Dla p = p* oba równe 1.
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
        // Sieczna przez p* i p_g: objętość w p_g dokładna.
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
