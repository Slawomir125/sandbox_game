//! Solver ciśnienia (krok 4 roadmapy, specyfikacja sekcja 5): Stable Fluids
//! (Jos Stam) — diffuse → project → advect, stabilne numerycznie przy dużym
//! kroku czasowym (stąd wybór tej metody zamiast pełnego, jawnego rozwiązania
//! ściśliwych równań Naviera-Stokesa, które przy naszym dt=1/60s i dx=5cm
//! byłoby katastrofalnie niestabilne — kryterium CFL dla fal akustycznych
//! wymagałoby dt rzędu 10⁻⁴ s).
//!
//! Na razie TYLKO gaz (komórki Empty) bierze udział w polu ciśnienia/prędkości
//! — ciała stałe i woda są dla przepływu nieprzepuszczalne (ich prędkość jest
//! zawsze zerowana), zgodnie z tym samym podziałem co dyfuzja O2/dymu z kroku 3.
//! To właśnie ten solver daje wreszcie prawdziwą konwekcję (unoszenie się
//! gorącego powietrza), której brakowało w kroku 3 — stamtąd wolne tempo
//! spalania w otwartym powietrzu powinno teraz zauważalnie przyspieszyć.

/// Stała gazowa dla powietrza, J/(kg·K) — używana do wyliczenia gęstości
/// lokalnej z prawa gazu doskonałego (ρ = P/(R·T)) na potrzeby unoszenia
/// wyporowego (przybliżenie Boussinesqa: gęstość zależy tylko od temperatury,
/// wpływ lokalnych wahań ciśnienia na gęstość jest pomijalny przy poddźwiękowym
/// przepływie — to standardowe, fizycznie uzasadnione uproszczenie, nie
/// obcięcie na skróty).
pub const R_SPECIFIC_AIR: f32 = 287.05;

/// Uniwersalna stała gazowa, J/(mol·K) — do wyliczenia stałej właściwej
/// R_specific = R_UNIVERSAL/masa_molowa dla DOWOLNEGO gazu (nie tylko
/// powietrza), potrzebne od kroku 6: para wodna ma inną masę molową niż
/// powietrze (18 vs ~29 g/mol), więc jest lżejsza od powietrza nawet w tej
/// samej temperaturze — to osobny, realny wkład do wyporności obok samej
/// różnicy temperatur.
pub const R_UNIVERSAL: f32 = 8.314;

/// Domyślne ciśnienie otoczenia — 1 atm.
pub const DEFAULT_AMBIENT_PRESSURE_PA: f32 = 101_325.0;

/// Domyślne przyspieszenie grawitacyjne.
pub const DEFAULT_GRAVITY_M_S2: f32 = 9.81;

/// Liczba iteracji Jacobiego przy rozwiązywaniu równania Poissona dla ciśnienia.
/// 20 to standardowy kompromis w solverach czasu rzeczywistego: zbieżność nie
/// jest pełna (Jacobi zbiega wolno dla niskich częstotliwości błędu na dużej
/// siatce), ale wystarcza do wizualnie/rozgrywkowo poprawnego, w większości
/// bezdywergencyjnego pola — pełna precyzja numeryczna nie jest tu celem
/// (por. uzasadnienie wyboru Stable Fluids w ogóle, wyżej).
pub const JACOBI_ITERATIONS: usize = 20;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ideal_gas_density_matches_materials_database_at_ambient_conditions() {
        // Sanity check spójności: ta sama gęstość powietrza (1.2 kg/m³) powinna
        // wyjść z prawa gazu doskonałego przy warunkach otoczenia, co jest już
        // zakodowane wprost w materials::database jako Material::Empty.density.
        let rho = DEFAULT_AMBIENT_PRESSURE_PA / (R_SPECIFIC_AIR * 293.15);
        assert!((rho - 1.2).abs() < 0.01, "wyszło {rho}, oczekiwano ~1.2");
    }
}
