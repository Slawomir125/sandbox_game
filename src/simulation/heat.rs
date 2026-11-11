//! Wzory fizyczne dla dyfuzji ciepła i uproszczonego spalania, oddzielone od
//! struktury danych (world::grid::Grid) — zgodnie z sugerowaną strukturą
//! projektu (specyfikacja, sekcja 12).

/// Rozmiar komórki w metrach, przyjęty do przeliczeń dyfuzji cieplnej.
/// 5 cm: sensowna skala dla urządzenia stołowego (np. bimbrownia). Przy tej
/// wartości jawny (explicit) schemat dyfuzji jest stabilny dla dt=1/60s dla
/// wszystkich materiałów z bazy z dużym zapasem (nawet dla powietrza, które ma
/// największą dyfuzyjność cieplną spośród obecnych materiałów) — sprawdzone
/// osobno przez kryterium stabilności dt ≤ dx²/(4α); zapas jest rzędu 1000×,
/// więc na razie nie potrzeba sub-krokowania (patrz SIM_HZ / accumulator w main.rs,
/// gotowe do włączenia, gdyby to się zmieniło przy sprzężeniu z resztą fizyki).
pub const CELL_SIZE_M: f32 = 0.05;


/// Zasięg promieniowania w komórkach (poprzednio: tylko 1 — bezpośredni
/// sąsiad). Realne promieniowanie działa na odległość, z natężeniem
/// spadającym jak 1/r² (prawo odwrotnych kwadratów) — bez tego ogień nigdy
/// nie mógł "przeskoczyć" nawet małej przerwy powietrznej, bo gorące
/// powietrze unosi się (buoyancy) szybciej niż zdąży przewodzić ciepło do
/// kolejnej komórki. 8 komórek × 5cm = 40cm, sensowny zasięg dla
/// urządzenia stołowego. Nie modelujemy przesłaniania (line-of-sight) —
/// uproszczenie świadome, żeby uniknąć drogiego raycastingu; ściana
/// bezpośrednio między źródłem a celem nie blokuje ciepła.
pub const RADIATION_MAX_RANGE_CELLS: i32 = 8;

/// Próg temperatury powyżej którego aktywuje się model promieniowania.
pub const RADIATION_THRESHOLD_K: f32 = 900.0;
pub const RADIATION_EMISSIVITY: f32 = 0.9;
pub const SIGMA: f32 = 5.67e-8;


/// Orientacyjna adiabatyczna temperatura płomienia drewna (realny rząd
/// wielkości: dyfuzyjny płomień drewna to ok. 1000-1500K, stan ustalony w
/// którym tempo wydzielania ciepła równoważy tempo strat). To NIE jest
/// dowolna "sztuczka gry" — w rzeczywistości większość energii spalania i tak
/// ucieka jako promieniowanie/unoszące się gorące spaliny (tego jeszcze nie
/// modelujemy osobno), więc realna temperatura płomienia i tak nie przekracza
/// tego rzędu wielkości nawet przy w pełni policzonym bilansie energii.
/// Średnia harmoniczna przewodności cieplnej dwóch sąsiadujących komórek.
pub fn harmonic_mean(k1: f32, k2: f32) -> f32 {
    if k1 + k2 <= f32::EPSILON {
        0.0
    } else {
        2.0 * k1 * k2 / (k1 + k2)
    }
}

/// Domyślna temperatura płomienia — gracz może ją zmienić suwakiem.
/// Realny zakres płomieni: 600K (tlące drewno) do ~3500K (acetylen).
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
        // Granica dobry_przewodnik/izolator: wynik bliższy izolatorowi niż
        // średniej arytmetycznej — tak zachowuje się prawdziwy opór cieplny w szeregu.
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
