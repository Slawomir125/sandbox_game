//! Automatyzacja (krok 8, spec. sekcja 8): czujniki + siłowniki + prosty
//! system sygnałowy (wartości ciągłe, próg czujnika przełącza siłownik).
//! Świadomie NIE pełny język skryptowy — spec. wprost mówi, że na start
//! wystarczy prosty graf węzłów ("czujnik -> próg -> siłownik").
//!
//! Ten moduł trzyma definicje (Sensor/Actuator/AutomationRule); odczyt
//! czujników i zastosowanie efektu siłownika żyje w world::grid::Grid, bo
//! potrzebuje bezpośredniego dostępu do pól SoA (temperature/pressure/
//! material/velocity) — ten sam podział odpowiedzialności co
//! simulation::heat / simulation::combustion (wzory tutaj, dane tam).

/// Odczytuje ciągłą wartość ze świata. Jednostki zależą od typu: K dla
/// temperatury, Pa dla ciśnienia, 0..1 (ułamek wypełnienia) dla poziomu cieczy.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // w pełni zaimplementowane i przetestowane; domyślna scena w main.rs używa na razie tylko Temperature
pub enum Sensor {
    Temperature { x: usize, y: usize },
    Pressure { x: usize, y: usize },
    /// Ułamek komórek Material::Water w pionowej kolumnie [y_top, y_bottom]
    /// (włącznie) pod x — "poziom cieczy w zbiorniku" z sekcji 8, ciągły,
    /// nie binarny pełny/pusty.
    LiquidLevel { x: usize, y_top: usize, y_bottom: usize },
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // jw. — Valve/Pump przetestowane w world::grid::tests, nieużyte jeszcze w domyślnej scenie
pub enum Actuator {
    /// Blokuje przepływ (zamienia komórkę w Wall) gdy aktywny; przywraca
    /// Empty przy dezaktywacji — ale TYLKO jeśli sam zawór ją tam wcześniej
    /// postawił (nie nadpisuje np. wody, która organicznie tam wpłynęła przy
    /// otwartym zaworze).
    Valve { x: usize, y: usize },
    /// Dodaje energię cieplną komórkom w promieniu, rozłożoną wg RZECZYWISTEJ
    /// masy cieplnej każdej komórki (masa = gęstość materiału × objętość
    /// komórki, ciepło właściwe z bazy materiałów) — nie stały przyrost
    /// temperatury na komórkę.
    Heater { x: usize, y: usize, radius: isize, power_watts: f32 },
    /// Wymusza (nadpisuje, nie dodaje) prędkość komórek gazu w promieniu —
    /// "pompa" z sekcji 8. Nie działa na ciała stałe/ciecze (te i tak nie
    /// niosą velocity w tym modelu, patrz krok 4).
    Pump { x: usize, y: usize, radius: isize, vx: f32, vy: f32 },
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // ActivateAbove przetestowane, nieużyte jeszcze w domyślnej scenie
pub enum ThresholdMode {
    /// Siłownik aktywny, gdy wartość czujnika > próg.
    ActivateAbove,
    /// Siłownik aktywny, gdy wartość czujnika < próg.
    ActivateBelow,
}

impl ThresholdMode {
    pub fn is_active(self, value: f32, threshold: f32) -> bool {
        match self {
            ThresholdMode::ActivateAbove => value > threshold,
            ThresholdMode::ActivateBelow => value < threshold,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AutomationRule {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
    pub actuator: Actuator,
}
