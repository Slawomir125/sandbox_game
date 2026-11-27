//! Gatunki chemiczne fazy gazowej (krok 6, M1): skład każdej komórki gazu
//! to wektor gęstości cząstkowych ρₖ [kg/m³]. Ciśnienie wynika z prawa gazu
//! doskonałego p = Σ (ρₖ/Mₖ)·R·T (sadza jako cząstki stałe nie wnosi moli),
//! energia wewnętrzna z cv(T) każdego gatunku.
//!
//! Ciepło właściwe jest liniowe w temperaturze, cp(T) = a + b·T — dopasowanie
//! do tablic (NIST/JANAF) w zakresie ~300–2500 K z błędem kilku procent.
//! Dzięki liniowości energia wewnętrzna jest kwadratowa w T i odwracalna
//! wzorem zamkniętym (`temperature_from_energy`), bez iteracji.

/// Uniwersalna stała gazowa [J/(mol·K)].
pub const R_UNIVERSAL: f64 = 8.314_462_618;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Species {
    N2 = 0,
    O2 = 1,
    H2O = 2,
    CO2 = 3,
    /// Opary benzyny — surogat: izooktan C8H18.
    Gasoline = 4,
    /// Opary oleju napędowego — surogat: n-dodekan C12H26.
    Diesel = 5,
    /// Opary etanolu C2H5OH (destylacja).
    Ethanol = 6,
    /// Sadza (węgiel w postaci cząstek) — niesiona z gazem, nie wnosi ciśnienia.
    Soot = 7,
    /// Mgła — krople cieczy zawieszone w gazie (cząstki: masa i pojemność
    /// cieplna, bez ciśnienia). Powstają ze skraplania przesyconej pary i z
    /// rozpylania (wtrysk), parują w nienasyconym gazie, opadają grawitacyjnie.
    WaterMist = 8,
    EthanolMist = 9,
    GasolineMist = 10,
    DieselMist = 11,
}

pub const NS: usize = 12;

pub const ALL_SPECIES: [Species; NS] = [
    Species::N2,
    Species::O2,
    Species::H2O,
    Species::CO2,
    Species::Gasoline,
    Species::Diesel,
    Species::Ethanol,
    Species::Soot,
    Species::WaterMist,
    Species::EthanolMist,
    Species::GasolineMist,
    Species::DieselMist,
];

#[derive(Clone, Copy, Debug)]
pub struct SpeciesProps {
    /// kg/mol
    pub molar_mass: f64,
    /// cp(T) = cp_a + cp_b·T  [J/(kg·K)]
    pub cp_a: f64,
    pub cp_b: f64,
    /// Cząstki stałe (sadza): masa i pojemność cieplna tak, ciśnienie nie.
    pub particulate: bool,
}

pub const fn props(s: Species) -> SpeciesProps {
    match s {
        Species::N2 => SpeciesProps { molar_mass: 0.028_013, cp_a: 985.0, cp_b: 0.135, particulate: false },
        Species::O2 => SpeciesProps { molar_mass: 0.031_999, cp_a: 880.0, cp_b: 0.155, particulate: false },
        Species::H2O => SpeciesProps { molar_mass: 0.018_015, cp_a: 1650.0, cp_b: 0.58, particulate: false },
        Species::CO2 => SpeciesProps { molar_mass: 0.044_010, cp_a: 800.0, cp_b: 0.31, particulate: false },
        Species::Gasoline => SpeciesProps { molar_mass: 0.114_230, cp_a: 900.0, cp_b: 2.5, particulate: false },
        Species::Diesel => SpeciesProps { molar_mass: 0.170_340, cp_a: 900.0, cp_b: 2.4, particulate: false },
        Species::Ethanol => SpeciesProps { molar_mass: 0.046_070, cp_a: 870.0, cp_b: 1.83, particulate: false },
        Species::Soot => SpeciesProps { molar_mass: 0.012_011, cp_a: 600.0, cp_b: 1.0, particulate: true },
        Species::WaterMist => SpeciesProps { molar_mass: 0.018_015, cp_a: 4186.0, cp_b: 0.0, particulate: true },
        Species::EthanolMist => SpeciesProps { molar_mass: 0.046_070, cp_a: 2440.0, cp_b: 0.0, particulate: true },
        Species::GasolineMist => SpeciesProps { molar_mass: 0.114_230, cp_a: 2100.0, cp_b: 0.0, particulate: true },
        Species::DieselMist => SpeciesProps { molar_mass: 0.170_340, cp_a: 2050.0, cp_b: 0.0, particulate: true },
    }
}

// ── Substancje lotne: para ↔ mgła ↔ ciecz ───────────────────────────────

/// Substancja, która może istnieć jako ciecz, mgła (krople) i para.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Volatile {
    Water,
    Ethanol,
    Gasoline,
    Diesel,
    Nitrogen,
}

pub const ALL_VOLATILES: [Volatile; 5] =
    [Volatile::Water, Volatile::Ethanol, Volatile::Gasoline, Volatile::Diesel, Volatile::Nitrogen];

#[derive(Clone, Copy, Debug)]
pub struct VolatileProps {
    pub vapor: Species,
    /// Gatunek mgły (None — azot: ciekły azot nie tworzy trwałej mgły w
    /// warunkach otoczenia).
    pub mist: Option<Species>,
    /// Ciepło parowania [J/kg].
    pub latent_heat: f64,
    /// Gęstość cieczy [kg/m³].
    pub liquid_density: f64,
    /// Ciepło właściwe cieczy [J/(kg·K)].
    pub liquid_cp: f64,
    /// Antoine: log10(p[mmHg]) = A − B/(C + T[°C]).
    antoine: (f64, f64, f64),
}

pub const fn volatile_props(v: Volatile) -> VolatileProps {
    match v {
        // Antoine dla wody (1–100°C, NIST/Perry).
        Volatile::Water => VolatileProps {
            vapor: Species::H2O, mist: Some(Species::WaterMist),
            latent_heat: 2.257e6, liquid_density: 1000.0, liquid_cp: 4186.0,
            antoine: (8.07131, 1730.63, 233.426),
        },
        Volatile::Ethanol => VolatileProps {
            vapor: Species::Ethanol, mist: Some(Species::EthanolMist),
            latent_heat: 0.841e6, liquid_density: 789.0, liquid_cp: 2440.0,
            antoine: (8.20417, 1642.89, 230.300),
        },
        // Izooktan (2,2,4-trimetylopentan).
        Volatile::Gasoline => VolatileProps {
            vapor: Species::Gasoline, mist: Some(Species::GasolineMist),
            latent_heat: 0.307e6, liquid_density: 700.0, liquid_cp: 2100.0,
            antoine: (6.81189, 1257.840, 220.735),
        },
        // n-dodekan.
        Volatile::Diesel => VolatileProps {
            vapor: Species::Diesel, mist: Some(Species::DieselMist),
            latent_heat: 0.256e6, liquid_density: 832.0, liquid_cp: 2050.0,
            antoine: (6.99765, 1639.27, 181.835),
        },
        Volatile::Nitrogen => VolatileProps {
            vapor: Species::N2, mist: None,
            latent_heat: 0.1988e6, liquid_density: 808.0, liquid_cp: 2040.0,
            antoine: (6.49457, 255.68, 266.55),
        },
    }
}

/// Ciśnienie pary nasyconej czystej substancji [Pa] (równanie Antoine'a).
/// Poza zakresem dopasowania ekstrapolowane — przy bardzo wysokich T
/// ograniczone, żeby nie produkować absurdalnych liczb.
pub fn saturation_pressure(v: Volatile, temperature_k: f64) -> f64 {
    let (a, b, c) = volatile_props(v).antoine;
    let t_c = temperature_k - 273.15;
    let denom = (c + t_c).max(1.0);
    let mmhg = 10f64.powf(a - b / denom);
    (mmhg * 133.322).min(1.0e8)
}

/// Temperatura wrzenia czystej substancji pod ciśnieniem p [K].
pub fn boiling_temperature(v: Volatile, pressure_pa: f64) -> f64 {
    let (a, b, c) = volatile_props(v).antoine;
    let mmhg = (pressure_pa / 133.322).max(1e-6);
    b / (a - mmhg.log10()) - c + 273.15
}

/// Skład gazu w jednej komórce: gęstości cząstkowe [kg/m³].
pub type GasState = [f32; NS];

pub const NO_GAS: GasState = [0.0; NS];

/// Udziały masowe suchego powietrza (bez argonu — doliczony do N₂).
pub const AIR_MASS_FRACTION_N2: f64 = 0.767;
pub const AIR_MASS_FRACTION_O2: f64 = 0.233;

/// Masa molowa powietrza o powyższym składzie [kg/mol].
pub fn air_molar_mass() -> f64 {
    1.0 / (AIR_MASS_FRACTION_N2 / props(Species::N2).molar_mass
        + AIR_MASS_FRACTION_O2 / props(Species::O2).molar_mass)
}

/// Gęstość powietrza przy danym ciśnieniu i temperaturze [kg/m³].
pub fn air_density(pressure_pa: f64, temperature_k: f64) -> f64 {
    pressure_pa * air_molar_mass() / (R_UNIVERSAL * temperature_k)
}

/// Komórka czystego powietrza o zadanym p, T.
pub fn air_state(pressure_pa: f64, temperature_k: f64) -> GasState {
    let rho = air_density(pressure_pa, temperature_k);
    let mut g = NO_GAS;
    g[Species::N2 as usize] = (rho * AIR_MASS_FRACTION_N2) as f32;
    g[Species::O2 as usize] = (rho * AIR_MASS_FRACTION_O2) as f32;
    g
}

/// Komórka czystego gatunku `s` (nie-cząstkowego) o zadanym p, T.
#[allow(dead_code)] // testy / scenariusze
pub fn pure_state(s: Species, pressure_pa: f64, temperature_k: f64) -> GasState {
    let mut g = NO_GAS;
    g[s as usize] = (pressure_pa * props(s).molar_mass / (R_UNIVERSAL * temperature_k)) as f32;
    g
}

pub fn total_density(g: &GasState) -> f64 {
    g.iter().map(|&r| r as f64).sum()
}

/// Liczba moli gazu (bez cząstek) na m³.
pub fn molar_concentration(g: &GasState) -> f64 {
    let mut n = 0.0;
    for s in ALL_SPECIES {
        let p = props(s);
        if !p.particulate {
            n += g[s as usize] as f64 / p.molar_mass;
        }
    }
    n
}

/// Ciśnienie z prawa gazu doskonałego [Pa].
pub fn pressure(g: &GasState, temperature_k: f64) -> f64 {
    molar_concentration(g) * R_UNIVERSAL * temperature_k
}

/// Współczynniki energii wewnętrznej na m³: E(T) = A·T + B·T² [J/m³],
/// gdzie A = Σ ρₖ·(aₖ − Rₖ), B = Σ ρₖ·bₖ/2 (cv = cp − R/M dla gazów).
pub fn energy_coefficients(g: &GasState) -> (f64, f64) {
    let mut a = 0.0;
    let mut b = 0.0;
    for s in ALL_SPECIES {
        let p = props(s);
        let rho = g[s as usize] as f64;
        if rho == 0.0 {
            continue;
        }
        let r_spec = if p.particulate { 0.0 } else { R_UNIVERSAL / p.molar_mass };
        a += rho * (p.cp_a - r_spec);
        b += rho * p.cp_b * 0.5;
    }
    (a, b)
}

/// (cv, cp) na m³ w jednym przejściu po gatunkach — te same wyniki co
/// `heat_capacity_cv` / `heat_capacity_cp` (ta sama kolejność sumowania).
pub fn heat_capacities(g: &GasState, temperature_k: f64) -> (f64, f64) {
    let (mut a, mut b, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for s in ALL_SPECIES {
        let p = props(s);
        let rho = g[s as usize] as f64;
        if !p.particulate {
            n += rho / p.molar_mass;
        }
        if rho == 0.0 {
            continue;
        }
        let r_spec = if p.particulate { 0.0 } else { R_UNIVERSAL / p.molar_mass };
        a += rho * (p.cp_a - r_spec);
        b += rho * p.cp_b * 0.5;
    }
    let cv = a + 2.0 * b * temperature_k;
    (cv, cv + n * R_UNIVERSAL)
}

/// Energia wewnętrzna na m³ [J/m³] (zero przy T=0 K).
pub fn internal_energy(g: &GasState, temperature_k: f64) -> f64 {
    let (a, b) = energy_coefficients(g);
    a * temperature_k + b * temperature_k * temperature_k
}

/// Odwrotność `internal_energy`: T z E i składu (pierwiastek dodatni).
pub fn temperature_from_energy(g: &GasState, energy: f64) -> f64 {
    let (a, b) = energy_coefficients(g);
    if a <= 0.0 {
        return 0.0;
    }
    let e = energy.max(0.0);
    if b <= 1e-12 {
        return e / a;
    }
    (-a + (a * a + 4.0 * b * e).sqrt()) / (2.0 * b)
}

/// Pojemność cieplna przy stałej objętości na m³ [J/(m³·K)] w temperaturze T.
pub fn heat_capacity_cv(g: &GasState, temperature_k: f64) -> f64 {
    let (a, b) = energy_coefficients(g);
    a + 2.0 * b * temperature_k
}

/// Pojemność cieplna przy stałym ciśnieniu na m³ [J/(m³·K)].
#[allow(dead_code)] // używane od M2 (przewodzenie w gazie)
pub fn heat_capacity_cp(g: &GasState, temperature_k: f64) -> f64 {
    heat_capacity_cv(g, temperature_k) + molar_concentration(g) * R_UNIVERSAL
}

/// Wykładnik adiabaty γ = cp/cv mieszaniny.
pub fn gamma(g: &GasState, temperature_k: f64) -> f64 {
    let cv = heat_capacity_cv(g, temperature_k);
    if cv <= 0.0 {
        return 1.4;
    }
    (cv + molar_concentration(g) * R_UNIVERSAL) / cv
}

/// Udział masowy gatunku `s` (0 dla pustej komórki).
pub fn mass_fraction(g: &GasState, s: Species) -> f64 {
    let total = total_density(g);
    if total <= 0.0 {
        0.0
    } else {
        g[s as usize] as f64 / total
    }
}

/// Średnia masa molowa gazu (bez cząstek) [kg/mol].
#[allow(dead_code)] // diagnostyka/sensory składu
pub fn mean_molar_mass(g: &GasState) -> f64 {
    let n = molar_concentration(g);
    if n <= 0.0 {
        return air_molar_mass();
    }
    let mut m = 0.0;
    for s in ALL_SPECIES {
        if !props(s).particulate {
            m += g[s as usize] as f64;
        }
    }
    m / n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn air_at_ambient_matches_textbook_density() {
        let rho = air_density(101_325.0, 293.15);
        assert!((rho - 1.204).abs() < 0.01, "ρ powietrza = {rho}");
    }

    #[test]
    fn pressure_round_trips_through_air_state() {
        let g = air_state(101_325.0, 293.15);
        let p = pressure(&g, 293.15);
        assert!((p - 101_325.0).abs() < 1.0, "p = {p}");
    }

    #[test]
    fn energy_inversion_is_exact() {
        let mut g = air_state(101_325.0, 293.15);
        g[Species::CO2 as usize] = 0.2;
        g[Species::H2O as usize] = 0.1;
        for t in [100.0, 293.15, 900.0, 2500.0] {
            let e = internal_energy(&g, t);
            let back = temperature_from_energy(&g, e);
            assert!((back - t).abs() < 1e-6 * t, "T={t} -> {back}");
        }
    }

    #[test]
    fn air_gamma_is_about_1_4_at_room_temperature() {
        let g = air_state(101_325.0, 293.15);
        let gm = gamma(&g, 293.15);
        assert!((gm - 1.40).abs() < 0.01, "γ = {gm}");
    }

    #[test]
    fn water_boils_at_100c_and_gasoline_is_more_volatile_than_diesel() {
        let tb = boiling_temperature(Volatile::Water, 101_325.0);
        assert!((tb - 373.15).abs() < 0.5, "T wrzenia wody = {tb}");
        let p_g = saturation_pressure(Volatile::Gasoline, 293.15);
        let p_d = saturation_pressure(Volatile::Diesel, 293.15);
        assert!(p_g > 3_000.0 && p_g < 8_000.0, "p_sat izooktanu w 20°C = {p_g}");
        assert!(p_d < 50.0, "p_sat dodekanu w 20°C = {p_d}");
        let tn = boiling_temperature(Volatile::Nitrogen, 101_325.0);
        assert!((tn - 77.3).abs() < 1.0, "T wrzenia N₂ = {tn}");
    }

    #[test]
    fn soot_adds_mass_but_not_pressure() {
        let mut g = air_state(101_325.0, 293.15);
        let p0 = pressure(&g, 293.15);
        g[Species::Soot as usize] = 0.5;
        assert_eq!(pressure(&g, 293.15), p0);
        assert!(total_density(&g) > 1.6);
    }
}
