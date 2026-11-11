//! Ściśliwość gazu (uzupełnienie kroku 4/5): prawdziwa MASA gazu w komórce.
//!
//! Do tej pory `Grid::pressure` było wyłącznie mnożnikiem Lagrange'a z projekcji
//! Stable Fluids — narzędziem do wymuszenia bezdywergencyjności pola prędkości,
//! nie reprezentacją tego, ile gazu faktycznie siedzi w komórce. Skutek: gazu
//! nie dało się sprężyć — pompowanie do zamkniętego zbiornika nie budowało
//! nadciśnienia, a lokalna temperatura wrzenia czytała jeden globalny skalar
//! `ambient_pressure_pa` zamiast warunków panujących w danym miejscu.
//!
//! Ten moduł dokłada brakujący stopień swobody: liczbę moli gazu `n` na
//! komórkę. Ciśnienie bezwzględne wynika wtedy wprost z równania stanu gazu
//! doskonałego P = nRT/V:
//!   * sprężenie (więcej moli w tej samej objętości) PODNOSI ciśnienie,
//!   * ogrzanie przy stałej masie podnosi ciśnienie (prawo Gay-Lussaca),
//!   * upust obniża je,
//! a wszystko to jest lokalne — per komórka, nie globalne.
//!
//! ## Dlaczego relaksacja dyfuzyjna, a nie pełne ściśliwe Naviera-Stokesa
//!
//! Uzasadnienie z `pressure.rs` nadal obowiązuje: przy dx=5cm i dt=1/60s
//! kryterium CFL dla fal akustycznych (c≈343 m/s) wymagałoby dt rzędu 10⁻⁴s.
//! Nie rozwiązujemy więc fal dźwiękowych. Transport masy między sąsiadującymi
//! komórkami gazu modelujemy jako jawną relaksację napędzaną różnicą ciśnień
//! (ten sam numeryczny wzorzec co istniejąca dyfuzja O2/dymu i Jacobi solvera
//! ciśnienia — patrz `Grid::step_gas_transport`).
//!
//! Co to daje, a czego nie:
//!   * DAJE poprawny stan ustalony (równowagę ciśnień) i poprawną fizykę
//!     zamkniętej objętości — sedno zbiornika, butli i destylarki.
//!   * NIE daje prawidłowej PRĘDKOŚCI propagacji zaburzenia (rozchodzi się
//!     dyfuzyjnie, nie z prędkością dźwięku). Fale uderzeniowe zostają tam,
//!     gdzie były: jako osobny impuls prędkości w `inject_shockwave`.

use super::heat::CELL_SIZE_M;
use super::pressure::R_UNIVERSAL;

/// Objętość jednej komórki [m³] — ta sama konwencja co `combustion::cell_volume`.
pub fn cell_volume_m3() -> f32 {
    CELL_SIZE_M * CELL_SIZE_M * CELL_SIZE_M
}

/// Liczba moli gazu w komórce przy zadanym ciśnieniu i temperaturze: n = PV/(RT).
pub fn moles_at(pressure_pa: f32, temperature_k: f32) -> f32 {
    (pressure_pa * cell_volume_m3() / (R_UNIVERSAL * temperature_k.max(1.0))).max(0.0)
}

/// Ciśnienie bezwzględne z liczby moli i temperatury: P = nRT/V.
pub fn pressure_from_moles(moles: f32, temperature_k: f32) -> f32 {
    (moles.max(0.0) * R_UNIVERSAL * temperature_k.max(1.0) / cell_volume_m3()).max(0.0)
}

/// Ułamek różnicy (wyrażonej w molach docelowych) wyrównywany w jednej
/// sub-iteracji transportu, na jednego sąsiada. Schemat jawny typu
/// dyfuzyjnego — warunek stabilności to suma współczynników po WSZYSTKICH
/// sąsiadach ≤ 1, czyli pojedynczy współczynnik ≤ 0.25 (4 sąsiedzi). 0.2
/// zostawia margines i wciąż daje szybką zbieżność.
pub const PRESSURE_RELAXATION_PER_NEIGHBOR: f32 = 0.2;

/// Liczba sub-iteracji transportu na jeden tick gry — ta sama sztuczka co
/// `JACOBI_ITERATIONS` w solverze ciśnienia i z tego samego powodu:
/// pojedyncza relaksacja rozprzestrzenia zaburzenie o ~1 komórkę na sub-krok,
/// więc bez podziału wyrównanie zbiornika trwałoby dziesiątki sekund gry, co
/// jest jawnie niefizyczne (gaz wyrównuje ciśnienie praktycznie natychmiast
/// względem tempa reszty symulacji). Koszt: 8× ta sama pętla, wciąż tańsze
/// niż 20 iteracji Jacobiego, które solver ciśnienia robi i tak co tick.
pub const TRANSPORT_ITERATIONS: usize = 8;

/// Ułamek moli komórki za pompą przenoszony do komórki przed pompą w jednym
/// ticku. 0.05 → ok. 95% zawartości komórki źródłowej przenosi się w ~1s
/// (przy 60 ticków/s), czyli pompa jest odczuwalna w skali gracza, ale nie
/// teleportuje całej zawartości jednym tickiem.
pub const PUMP_MOLES_FRACTION_PER_TICK: f32 = 0.05;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::pressure::DEFAULT_AMBIENT_PRESSURE_PA;

    const AMBIENT_T: f32 = 293.15;

    #[test]
    fn moles_and_pressure_are_exact_inverses() {
        let n = moles_at(DEFAULT_AMBIENT_PRESSURE_PA, AMBIENT_T);
        let p = pressure_from_moles(n, AMBIENT_T);
        assert!((p - DEFAULT_AMBIENT_PRESSURE_PA).abs() < 1.0, "wyszło {p}");
    }

    #[test]
    fn doubling_the_moles_in_a_fixed_volume_doubles_the_pressure() {
        // Prawo Boyle'a-Mariotte'a: sprężenie = więcej masy w tej samej
        // objętości = proporcjonalnie wyższe ciśnienie.
        let n = moles_at(DEFAULT_AMBIENT_PRESSURE_PA, AMBIENT_T);
        let p = pressure_from_moles(2.0 * n, AMBIENT_T);
        assert!(
            (p - 2.0 * DEFAULT_AMBIENT_PRESSURE_PA).abs() < 2.0,
            "wyszło {p}, oczekiwano ~{}",
            2.0 * DEFAULT_AMBIENT_PRESSURE_PA
        );
    }

    #[test]
    fn heating_a_sealed_cell_raises_pressure_proportionally_to_temperature() {
        // Prawo Gay-Lussaca: przy stałej masie i objętości P ∝ T.
        let n = moles_at(DEFAULT_AMBIENT_PRESSURE_PA, AMBIENT_T);
        let p_hot = pressure_from_moles(n, 2.0 * AMBIENT_T);
        assert!(
            (p_hot - 2.0 * DEFAULT_AMBIENT_PRESSURE_PA).abs() < 2.0,
            "wyszło {p_hot}"
        );
    }

    #[test]
    fn ambient_cell_holds_a_physically_sane_amount_of_air() {
        // Sanity check rzędu wielkości: komórka 5cm³ powietrza przy 1 atm.
        let n = moles_at(DEFAULT_AMBIENT_PRESSURE_PA, AMBIENT_T);
        assert!((0.004..0.007).contains(&n), "wyszło {n} mol");
    }

    #[test]
    fn relaxation_coefficient_satisfies_the_explicit_stability_bound() {
        // Schemat jawny: suma współczynników po 4 sąsiadach musi zostać ≤ 1,
        // inaczej wymiana masy oscyluje i wybucha numerycznie.
        assert!(4.0 * PRESSURE_RELAXATION_PER_NEIGHBOR <= 1.0);
    }
}
