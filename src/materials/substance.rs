#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum Material {
    Empty = 0,
    Sand = 1,
    Water = 2,
    Wall = 3,
    Wood = 4,
    Ash = 5,
    Rubble = 6,
    Iron = 7,
    Copper = 8,
    /// Aluminium — najlepszy stosunek k/ρ (α = 9.7e-5 m²/s vs żelazo 2.3e-5),
    /// lżejsze. Idealny do lekkich wymienników ciepła.
    Aluminium = 9,
    /// Stalowa rura — ciągnik dla gorących płynów/gazów. k=50, silna, niepalny.
    SteelPipe = 10,
    /// Plastikowa rura — termoizolacja. k=0.2, topi się przy 420K.
    PlasticPipe = 11,
    /// Lód — plateau 273K, topi się pobierając ciepło utajone (334 kJ/kg).
    Ice = 12,
    /// Ciekły azot — 77K, wrze przy kontakcie z ciepłem, paruje do N₂.
    LiquidNitrogen = 13,
    /// Pompa — przetłacza gaz i ciecz w kierunku pracy.
    /// Kierunek w fuel_fraction: 0=prawo 1=lewo 2=dół 3=góra.
    Pump = 14,
    /// Proch strzelniczy — zawiera własny utleniacz, detonuje przy 430K,
    /// uwalniając gorące gazy (fala ciśnienia).
    Gunpowder = 15,
    /// Benzyna — lotna ciecz (surogat: izooktan), paruje łatwo; spala się
    /// jako opary w gazie.
    Gasoline = 16,
    /// Węgiel — paliwo stałe, trudniejszy do zapalenia niż drewno.
    Coal = 17,
    /// Olej napędowy — mało lotna ciecz (surogat: n-dodekan), łatwy
    /// samozapłon oparów (wysoka liczba cetanowa).
    Diesel = 18,
    /// Zawór gazowy — zamknięty (stalowy grzybek, nieprzepuszczalny).
    /// Otwierany sygnałem automatyki (siłownik Valve) → `ValveOpen`.
    Valve = 19,
    /// Zawór gazowy otwarty — komórka przepuszcza gaz (zachowuje się jak
    /// gaz), ale pamięta, że jest zaworem i może się z powrotem zamknąć.
    ValveOpen = 20,
    /// Świeca zapłonowa — na sygnał tworzy gorące jądro zapłonu w gazie obok.
    SparkPlug = 21,
    /// Wtryskiwacz (pompowtryskiwacz) — na sygnał rozpyla ciekłe paliwo z
    /// sąsiedniej komórki do gazu po drugiej stronie.
    Injector = 22,
    /// Zawór zwrotny — zamknięty. Otwiera się sam, gdy ciśnienie przed nim
    /// przewyższa ciśnienie za nim (kierunek przepływu w fuel_fraction:
    /// 0=prawo 1=lewo 2=dół 3=góra), zamyka przy odwróceniu przepływu.
    CheckValve = 23,
    /// Zawór zwrotny otwarty — przepuszcza gaz w kierunku przepływu.
    CheckValveOpen = 24,
    /// Pustka po cieczy wypartej przez bryłę (objętość bryły zanurzonej w
    /// cieczy). Dla gazu ścianka; poza bryłą — "dziura", którą zalewa ciecz.
    /// Nie do postawienia przez gracza.
    BodyVoid = 25,
}

/// Pustka po cieczy wypartej przez bryłę.
pub fn is_body_void(m: Material) -> bool {
    m == Material::BodyVoid
}

/// Zawór dowolnego rodzaju w stanie otwartym (komórka gazowa, która pamięta,
/// że jest zaworem).
pub fn is_open_valve(m: Material) -> bool {
    matches!(m, Material::ValveOpen | Material::CheckValveOpen)
}

/// Ciecze: poruszają się automatem cieczy, parują, mogą wrzeć.
pub fn is_liquid(m: Material) -> bool {
    matches!(m, Material::Water | Material::Gasoline | Material::Diesel | Material::LiquidNitrogen)
}

#[derive(Clone, Copy, Debug)]
pub struct MaterialProps {
    pub thermal_conductivity: f32,
    pub specific_heat: f32,
    pub density: f32,
    pub movable: bool,
    pub is_gas: bool,
    pub flammable: bool,
    pub ignition_temperature: f32,
    pub fuel_energy_density: f32,
    pub oxygen_required_per_kg_fuel: f32,
    pub destruction_threshold_pa: f32,
    pub base_color: [u8; 4],
}
