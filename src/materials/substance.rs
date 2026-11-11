#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Material {
    Empty = 0,
    Sand = 1,
    Water = 2,
    Wall = 3,
    Wood = 4,
    Ash = 5,
    Rubble = 6,
    Steam = 7,
    Iron = 8,
    Copper = 9,
    /// Aluminium — najlepszy stosunek k/ρ (α = 9.7e-5 m²/s vs żelazo 2.3e-5),
    /// lżejsze. Idealny do lekkich wymienników ciepła.
    Aluminium = 10,
    /// Stalowa rura — ciągnik dla gorących płynów/gazów. k=50, silna, niepalny.
    SteelPipe = 11,
    /// Plastikowa rura — termoizolacja. k=0.2, topi się przy 420K.
    PlasticPipe = 12,
    /// Lód — plateau 273K, topi się pobierając ciepło utajone (334 kJ/kg).
    Ice = 13,
    /// Ciekły azot — 77K, wre turbulentnie od razu przy kontakcie z ciepłem,
    /// aktywnie chłodzi sąsiednie komórki, zamienia się w zimny gaz.
    LiquidNitrogen = 14,
    /// Pompa — wstrzykuje prędkość do sąsiednich gas/fluid co tick.
    /// Kierunek w fuel_fraction: 0=prawo 1=lewo 2=dół 3=góra.
    Pump = 15,
    /// Ogień — widoczna cząstka płomienia (gorący gaz, is_gas=true).
    /// Spawna się obok palących materiałów, żyje kilka ticków,
    /// gaśnie od wody lub braku O2, natychmiast zapala sąsiednie palne materiały.
    Fire = 16,
    /// Proch strzelniczy — samoizolujący (nie potrzebuje O2), detonuje natychmiast
    /// gdy temperatura >= 430K, wytwarza falę ciśnieniową i ogień.
    Gunpowder = 17,
    /// Benzyna — ciecz palna (gęstość 700, unosi się na wodzie),
    /// ignition_temperature=480K, bardzo wysokie fuel_energy_density.
    Gasoline = 18,
    /// Węgiel — jak drewno ale: twardszy do zapalenia (700K), pali się dłużej
    /// i goręcej (2000K vs 1200K), wyższe fuel_energy_density.
    Coal = 19,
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
    pub molar_mass_g_per_mol: f32,
    pub base_color: [u8; 4],
}
