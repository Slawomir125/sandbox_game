//! Model spalania paliw stałych/ciekłych z tlenem z gazu (specyfikacja,
//! sekcja 6). Tlen pobierany z gatunku O₂ sąsiednich komórek gazu, produkty
//! (CO₂ + H₂O) oddawane z powrotem jako masa gazu — bilans masy zamknięty.

/// Objętość jednej komórki, przyjęta jako sześcian o boku CELL_SIZE_M — to
/// jedyny sposób, żeby nadać bezwzględny sens masie paliwa/tlenu w symulacji
/// 2D (przy czystej dyfuzji temperatury głębia się skracała z równania i nie
/// była potrzebna; tutaj, przy bilansie masy, już jest).
pub const CELL_VOLUME_M3: f32 = {
    let s = super::heat::CELL_SIZE_M;
    s * s * s
};

use crate::materials::Material;

/// Udział masowy CO₂ w produktach spalania (reszta to H₂O), ze stechiometrii:
/// celuloza C₆H₁₀O₅ + 6O₂ → 6CO₂ + 5H₂O (264:90), izooktan C₈H₁₈ → 8CO₂ +
/// 9H₂O (352:162), węgiel C → CO₂, polietylen (CH₂)ₙ → CO₂ + H₂O (44:18).
pub fn co2_mass_fraction_of_products(fuel: Material) -> f32 {
    match fuel {
        Material::Wood => 264.0 / 354.0,
        Material::Gasoline => 352.0 / 514.0,
        Material::Coal => 1.0,
        Material::PlasticPipe => 44.0 / 62.0,
        _ => 0.75,
    }
}

/// Uzysk sadzy [kg/kg paliwa] przy spalaniu paliw stałych w płomieniu
/// dyfuzyjnym (rzędy wielkości z tablic SFPE: drewno ~0,015, polietylen
/// ~0,06; węgiel drzewny/kamienny pali się prawie bez dymu). Sadza czyni
/// płomień świecącym — to ona promieniuje (emisyjność gazu) — i dopala się
/// w gorącym gazie z tlenem.
pub fn soot_yield_of_solid(fuel: Material) -> f32 {
    match fuel {
        Material::Wood => 0.015,
        Material::PlasticPipe => 0.06,
        Material::Coal => 0.005,
        _ => 0.01,
    }
}

/// Promień (w komórkach), z jakiego płonąca komórka "zasysa" tlen —
/// poprzednio tylko 1 (bezpośredni sąsiad). Realny płomień pobiera powietrze
/// z obszaru wokół siebie (entrainment), nie z pojedynczego punktu kontaktu;
/// przy promieniu 1 gęsty, pionowy słup gorącego/zubożonego w tlen gazu nad
/// paliwem potrafił otoczyć WSZYSTKICH 4 bezpośrednich sąsiadów jednocześnie,
/// dusząc płomień mimo świeżego powietrza tuż obok (2 komórki dalej).
pub const O2_INTAKE_RADIUS_CELLS: i32 = 2;

/// Płomień gaśnie poniżej ok. 70% stężenia otoczenia — realne płomienie gasną
/// zwykle w okolicach 15% O2 objętościowo, przy 21% otoczenia to ~71%.
pub const OXYGEN_EXTINGUISH_FRACTION: f32 = 0.7;

/// Udział ciepła spalania paliwa stałego/ciekłego oddawany do gazu (płomień
/// nad powierzchnią). Reszta grzeje samo paliwo. Rząd wielkości z bilansów
/// pożarów: ~2/3 energii unosi konwekcja, ~1/3 to promieniowanie i
/// przewodzenie z powrotem do paliwa.
pub const FLAME_HEAT_FRACTION_TO_GAS: f32 = 0.7;

/// Najszybszy czas, w jakim może spłonąć jedna komórka drewna PRZY NIEOGRANICZONYM
/// tlenie — ograniczenie kinetyczne reakcji, niezależne od dostępności utleniacza.
pub const KINETIC_MAX_BURN_SECONDS: f32 = 5.0;

// ── Spalanie w fazie gazowej (opary paliw) ───────────────────────────────

use super::species::Species;

/// Paliwo spalane jako para w gazie.
#[derive(Clone, Copy, Debug)]
pub struct GasFuel {
    pub vapor: Species,
    /// Kinetyka globalna Westbrook & Dryer (1981):
    /// ω [mol/(cm³·s)] = A·exp(−Eₐ/RT)·[F]ᵃ·[O₂]ᵇ, stężenia w mol/cm³.
    pub wd_a: f64,
    pub wd_ea_j_mol: f64,
    pub wd_fuel_exp: f64,
    pub wd_o2_exp: f64,
    /// Stechiometria masowa na 1 kg paliwa.
    pub o2_per_kg: f64,
    pub co2_per_kg: f64,
    pub h2o_per_kg: f64,
    /// Wartość opałowa dolna [J/kg] (H₂O jako para).
    pub lhv: f64,
    /// Udział masy paliwa przechodzący w sadzę (zamiast CO₂).
    pub soot_yield: f64,
    pub ignition_delay: IgnitionDelay,
}

/// Korelacja opóźnienia samozapłonu τ(p, T) do całki Livengooda–Wu.
#[derive(Clone, Copy, Debug)]
pub enum IgnitionDelay {
    /// Douaud & Eyzat (1978), benzyny: τ[s] = 0.01768·(ON/100)^3.402·p[atm]^−1.7·exp(3800/T).
    DouaudEyzat { octane: f64 },
    /// Wolfer (1938), olej napędowy: τ[s] = 4.4e-4·p[bar]^−1.19·exp(4650/T).
    Wolfer,
}

impl IgnitionDelay {
    /// Opóźnienie zapłonu [s] przy ciśnieniu [Pa] i temperaturze [K].
    pub fn tau(&self, pressure_pa: f64, temperature_k: f64) -> f64 {
        match *self {
            IgnitionDelay::DouaudEyzat { octane } => {
                let p_atm = (pressure_pa / 101_325.0).max(1e-3);
                0.01768 * (octane / 100.0).powf(3.402) * p_atm.powf(-1.7) * (3800.0 / temperature_k).exp()
            }
            IgnitionDelay::Wolfer => {
                let p_bar = (pressure_pa / 1.0e5).max(1e-3);
                4.4e-4 * p_bar.powf(-1.19) * (4650.0 / temperature_k).exp()
            }
        }
    }
}

/// Paliwa gazowe: izooktan (benzyna), n-dodekan (olej napędowy), etanol.
pub const GAS_FUELS: [GasFuel; 3] = [
    // C8H18 + 12.5 O2 → 8 CO2 + 9 H2O
    GasFuel {
        vapor: Species::Gasoline,
        wd_a: 4.6e11, wd_ea_j_mol: 125_520.0, wd_fuel_exp: 0.25, wd_o2_exp: 1.5,
        o2_per_kg: 3.501, co2_per_kg: 3.082, h2o_per_kg: 1.419,
        lhv: 44.3e6, soot_yield: 0.003,
        ignition_delay: IgnitionDelay::DouaudEyzat { octane: 95.0 },
    },
    // C12H26 + 18.5 O2 → 12 CO2 + 13 H2O
    GasFuel {
        vapor: Species::Diesel,
        wd_a: 3.8e11, wd_ea_j_mol: 125_520.0, wd_fuel_exp: 0.25, wd_o2_exp: 1.5,
        o2_per_kg: 3.475, co2_per_kg: 3.100, h2o_per_kg: 1.375,
        lhv: 44.1e6, soot_yield: 0.01,
        ignition_delay: IgnitionDelay::Wolfer,
    },
    // C2H5OH + 3 O2 → 2 CO2 + 3 H2O
    GasFuel {
        vapor: Species::Ethanol,
        wd_a: 1.5e12, wd_ea_j_mol: 125_520.0, wd_fuel_exp: 0.15, wd_o2_exp: 1.6,
        o2_per_kg: 2.084, co2_per_kg: 1.911, h2o_per_kg: 1.173,
        lhv: 26.8e6, soot_yield: 0.0,
        ignition_delay: IgnitionDelay::DouaudEyzat { octane: 108.0 },
    },
];

/// Poniżej tej temperatury chemia przedzapłonowa jest pomijalna — całka
/// Livengooda–Wu nie narasta (bez tego mieszanka w temperaturze pokojowej
/// "zapaliłaby się" po godzinach).
pub const AUTOIGNITION_MIN_T_K: f64 = 500.0;
/// Powyżej tej temperatury reakcja biegnie bez względu na całkę zapłonu
/// (front płomienia / iskra).
pub const FLAME_REACTION_T_K: f64 = 1000.0;
/// Ciepło spalania sadzy (węgiel → CO₂) [J/kg].
pub const SOOT_LHV: f64 = 32.8e6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diesel_autoignites_much_sooner_than_gasoline_under_compression() {
        // Typowe warunki końca sprężania: ~40 bar, 850 K.
        let (p, t) = (40.0e5, 850.0);
        let tau_g = GAS_FUELS[0].ignition_delay.tau(p, t);
        let tau_d = GAS_FUELS[1].ignition_delay.tau(p, t);
        assert!(tau_d < 0.005, "olej napędowy: τ = {tau_d} s");
        assert!(tau_g > 1.5 * tau_d, "benzyna powinna mieć wyraźnie dłuższe opóźnienie: {tau_g} vs {tau_d}");
    }

    #[test]
    fn stoichiometry_conserves_mass() {
        for f in GAS_FUELS {
            let products = f.co2_per_kg + f.h2o_per_kg;
            assert!((1.0 + f.o2_per_kg - products).abs() < 0.01, "{:?}", f.vapor);
        }
    }

    #[test]
    fn cell_volume_matches_cell_size_cubed() {
        let expected = super::super::heat::CELL_SIZE_M.powi(3);
        assert!((CELL_VOLUME_M3 - expected).abs() < 1e-9);
    }
}
