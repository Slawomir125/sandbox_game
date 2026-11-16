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
/// temperatury, Pa dla ciśnienia, 0..1 dla poziomu cieczy, stopnie [0, 360)
/// dla kąta bryły, obr/min dla prędkości obrotowej, komórki dla położenia.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum Sensor {
    Temperature { x: usize, y: usize },
    Pressure { x: usize, y: usize },
    /// Ułamek komórek cieczy w pionowej kolumnie [y_top, y_bottom] pod x.
    LiquidLevel { x: usize, y_top: usize, y_bottom: usize },
    /// Kąt bryły w stopniach [0, okres) — "czujnik położenia wału"; okres
    /// 720° = czujnik wałka rozrządu (cykl czterosuwowy to dwa obroty).
    BodyAngle { body: usize, period_deg: f32 },
    /// Prędkość obrotowa bryły [obr/min].
    BodyRpm { body: usize },
    /// Położenie środka masy bryły [komórki].
    BodyPositionX { body: usize },
    BodyPositionY { body: usize },
    /// Czas symulacji od startu sceny [s] (sekwencje, np. rozrusznik tylko
    /// przez pierwsze sekundy).
    Time,
    /// Długość przegubu [komórki]: odległość między jego punktami
    /// zaczepienia — wysuw prowadnicy, długość sprężyny (np. położenie
    /// ciężarków regulatora odśrodkowego na ich prowadnicach).
    JointLength { joint: usize },
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum Actuator {
    /// Zawór gazowy: aktywny = OTWARTY. Działa na całą spójną grupę komórek
    /// zaworu (Valve/ValveOpen) zawierającą (x, y).
    Valve { x: usize, y: usize },
    /// Grzałka: energia rozłożona wg rzeczywistej pojemności cieplnej komórek.
    Heater { x: usize, y: usize, radius: isize, power_watts: f32 },
    /// Wymusza prędkość gazu w promieniu (wentylator).
    Pump { x: usize, y: usize, radius: isize, vx: f32, vy: f32 },
    /// Świeca zapłonowa: przy włączeniu sygnału (zbocze) gorące jądro
    /// zapłonu w gazie przy świecy.
    Spark { x: usize, y: usize },
    /// Wtryskiwacz: póki aktywny, rozpyla ciekłe paliwo z sąsiedniej
    /// komórki; wydatek z równania kryzy ṁ = C_d·A·√(2ρ·Δp).
    /// `dose_g` > 0 (reguła na oknie kąta wału): dawka na cykl [g] —
    /// rozłożona na okno proporcjonalnie do obrotu wału, więc nie zależy od
    /// obrotów (jak pompa wtryskowa); dysza nadal ogranicza wydatek. 0 —
    /// wtrysk ciągły przez całe okno (dawka maleje z obrotami).
    Injector { x: usize, y: usize, nozzle_area_mm2: f32, rail_pressure_bar: f32, dose_g: f32 },
    /// Silnik przegubu (np. rozrusznik): aktywny = włączony.
    JointMotor { joint: usize, speed_rad_s: f32, max_torque: f32 },
    /// Sprzęgło przekładni (zębatej, pasowej, listwowej): aktywne = sprzęgnięte.
    Clutch { joint: usize },
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum ThresholdMode {
    /// Siłownik aktywny, gdy wartość czujnika > próg.
    ActivateAbove,
    /// Siłownik aktywny, gdy wartość czujnika < próg.
    ActivateBelow,
    /// Aktywny w oknie [from, to]; gdy from > to — okno przez zero
    /// (np. kąt 340°…20°).
    Window { from: f32, to: f32 },
}

impl ThresholdMode {
    pub fn is_active(self, value: f32, threshold: f32) -> bool {
        match self {
            ThresholdMode::ActivateAbove => value > threshold,
            ThresholdMode::ActivateBelow => value < threshold,
            ThresholdMode::Window { from, to } => {
                if from <= to {
                    value >= from && value <= to
                } else {
                    value >= from || value <= to
                }
            }
        }
    }
}

/// Dodatkowy warunek reguły (AND): np. "wtrysk w oknie kątowym, ale tylko
/// poniżej 120 obr/min" (regulator obrotów).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Gate {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct AutomationRule {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
    pub actuator: Actuator,
    /// Opcjonalny drugi warunek (oba muszą być spełnione).
    #[serde(default)]
    pub gate: Option<Gate>,
    /// Reguła włączona (gracz może ją wyłączyć — np. ręczny rozrusznik).
    pub enabled: bool,
}

/// Siłownik w formacie scen v2/v3 (wtryskiwacz bez dawki) — kolejność
/// wariantów jak w `Actuator` (bincode koduje numer wariantu).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum ActuatorV3 {
    Valve { x: usize, y: usize },
    Heater { x: usize, y: usize, radius: isize, power_watts: f32 },
    Pump { x: usize, y: usize, radius: isize, vx: f32, vy: f32 },
    Spark { x: usize, y: usize },
    Injector { x: usize, y: usize, nozzle_area_mm2: f32, rail_pressure_bar: f32 },
    JointMotor { joint: usize, speed_rad_s: f32, max_torque: f32 },
    Clutch { joint: usize },
}

impl From<ActuatorV3> for Actuator {
    fn from(a: ActuatorV3) -> Self {
        match a {
            ActuatorV3::Valve { x, y } => Actuator::Valve { x, y },
            ActuatorV3::Heater { x, y, radius, power_watts } => Actuator::Heater { x, y, radius, power_watts },
            ActuatorV3::Pump { x, y, radius, vx, vy } => Actuator::Pump { x, y, radius, vx, vy },
            ActuatorV3::Spark { x, y } => Actuator::Spark { x, y },
            ActuatorV3::Injector { x, y, nozzle_area_mm2, rail_pressure_bar } => Actuator::Injector { x, y, nozzle_area_mm2, rail_pressure_bar, dose_g: 0.0 },
            ActuatorV3::JointMotor { joint, speed_rad_s, max_torque } => Actuator::JointMotor { joint, speed_rad_s, max_torque },
            ActuatorV3::Clutch { joint } => Actuator::Clutch { joint },
        }
    }
}

/// Reguła w formacie sceny v3 (siłownik bez dawki wtrysku).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct AutomationRuleV3 {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
    pub actuator: ActuatorV3,
    pub gate: Option<Gate>,
    pub enabled: bool,
}

impl From<AutomationRuleV3> for AutomationRule {
    fn from(r: AutomationRuleV3) -> Self {
        AutomationRule { sensor: r.sensor, threshold: r.threshold, mode: r.mode, actuator: r.actuator.into(), gate: r.gate, enabled: r.enabled }
    }
}

/// Reguła w formacie sceny v2 (bez `enabled`) — wczytywanie starych zapisów.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct AutomationRuleV2 {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
    pub actuator: ActuatorV3,
    pub gate: Option<Gate>,
}

impl From<AutomationRuleV2> for AutomationRule {
    fn from(r: AutomationRuleV2) -> Self {
        AutomationRule { sensor: r.sensor, threshold: r.threshold, mode: r.mode, actuator: r.actuator.into(), gate: r.gate, enabled: true }
    }
}
