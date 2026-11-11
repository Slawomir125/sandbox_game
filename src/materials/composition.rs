//! Mieszaniny cieczy/gazu (krok 7, spec. sekcja 7): sparse lista
//! {substancja, ułamek} per komórka, prawo Raoulta dla ciśnień cząstkowych,
//! uproszczone równanie Clausiusa-Clapeyrona dla zależności ciśnienia pary
//! nasyconej od temperatury. To jest dosłownie "cała fizyka destylacji
//! frakcyjnej, za darmo z modelu" (spec.) — niższy punkt wrzenia paruje
//! pierwszy, bo ma wyższe ciśnienie cząstkowe przy danej temperaturze; nigdzie
//! nie ma zaszytej na sztywno reguły "etanol paruje pierwszy".
//!
//! Ułamki w `Composition` są MASOWE (bardziej intuicyjne przy stawianiu
//! materiału przez gracza — "70% wody, 30% etanolu wagowo"), ale prawo
//! Raoulta jest zdefiniowane na ułamkach MOLOWYCH — konwersja w obie strony
//! jest jawna (mass_to_mole_fractions/mole_to_mass_fractions), nie pomijana.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SubstanceId {
    Water,
    Ethanol,
}

#[derive(Clone, Copy, Debug)]
pub struct SubstanceProps {
    pub boiling_point_at_1atm: f32,     // K
    pub latent_heat_vaporization: f32,  // J/kg
    pub molar_mass_g_per_mol: f32,
    pub density_liquid: f32,            // kg/m³
    pub specific_heat_liquid: f32,      // J/(kg·K)
    pub specific_heat_vapor: f32,       // J/(kg·K)
    pub base_color_liquid: [u8; 4],
}

/// UWAGA: wartości dla Water muszą się zgadzać z Material::Water w
/// materials/database.rs (świadome zdublowanie — Material::Water to "czysta
/// woda" jako przypadek szczególny, SubstanceId::Water to ten sam byt widziany
/// przez system mieszanin; niespójność między nimi byłaby błędem, nie stylem).
pub fn substance_properties(s: SubstanceId) -> SubstanceProps {
    match s {
        SubstanceId::Water => SubstanceProps {
            boiling_point_at_1atm: 373.15,
            latent_heat_vaporization: 2_260_000.0,
            molar_mass_g_per_mol: 18.015,
            density_liquid: 1000.0,
            specific_heat_liquid: 4186.0,
            specific_heat_vapor: 2080.0,
            base_color_liquid: [66, 135, 245, 210],
        },
        SubstanceId::Ethanol => SubstanceProps {
            boiling_point_at_1atm: 351.5, // 78.35°C
            latent_heat_vaporization: 841_000.0,
            molar_mass_g_per_mol: 46.07,
            density_liquid: 789.0,
            specific_heat_liquid: 2440.0,
            specific_heat_vapor: 1420.0, // rząd wielkości dla pary etanolu, umiarkowana pewność
            base_color_liquid: [205, 175, 250, 200], // odcień w stronę fioletu — odróżnialne od czystej wody
        },
    }
}

/// Spec. sekcja 2: "sparse list (max ~6 wpisów)". Tu 4 — z zapasem ponad
/// obecne 2 realne substancje (Water/Ethanol), bez sztucznego dobijania do 6.
pub const MAX_COMPONENTS: usize = 4;
pub type Composition = [Option<(SubstanceId, f32)>; MAX_COMPONENTS];
pub const EMPTY_COMPOSITION: Composition = [None; MAX_COMPONENTS];

pub fn pure(s: SubstanceId) -> Composition {
    let mut c = EMPTY_COMPOSITION;
    c[0] = Some((s, 1.0));
    c
}

pub fn binary_mix(a: SubstanceId, fraction_a: f32, b: SubstanceId) -> Composition {
    let mut c = EMPTY_COMPOSITION;
    c[0] = Some((a, fraction_a));
    c[1] = Some((b, 1.0 - fraction_a));
    c
}

const R_UNIVERSAL: f32 = 8.314; // J/(mol·K)
const P_REF: f32 = 101_325.0; // Pa

/// Uproszczone równanie Clausiusa-Clapeyrona: ciśnienie pary nasyconej czystej
/// substancji w danej temperaturze, przy założeniu stałego (niezależnego od T)
/// ciepła parowania — standardowe uproszczenie, wprost tak nazwane w spec.
pub fn saturation_vapor_pressure(s: SubstanceId, temperature: f32) -> f32 {
    let props = substance_properties(s);
    let r_specific = R_UNIVERSAL / (props.molar_mass_g_per_mol / 1000.0);
    let t_ref = props.boiling_point_at_1atm;
    P_REF * (-(props.latent_heat_vaporization / r_specific) * (1.0 / temperature - 1.0 / t_ref)).exp()
}

fn mass_to_mole_fractions(composition: &Composition) -> Composition {
    let total_moles: f32 = composition
        .iter()
        .filter_map(|e| *e)
        .map(|(s, mass_frac)| mass_frac / (substance_properties(s).molar_mass_g_per_mol / 1000.0))
        .sum();
    if total_moles <= 0.0 {
        return EMPTY_COMPOSITION;
    }
    let mut out = EMPTY_COMPOSITION;
    for (slot, entry) in out.iter_mut().zip(composition.iter()) {
        if let Some((s, mass_frac)) = entry {
            let moles = mass_frac / (substance_properties(*s).molar_mass_g_per_mol / 1000.0);
            *slot = Some((*s, moles / total_moles));
        }
    }
    out
}

fn mole_to_mass_fractions(composition: &Composition) -> Composition {
    let total_mass: f32 = composition
        .iter()
        .filter_map(|e| *e)
        .map(|(s, mole_frac)| mole_frac * (substance_properties(s).molar_mass_g_per_mol / 1000.0))
        .sum();
    if total_mass <= 0.0 {
        return EMPTY_COMPOSITION;
    }
    let mut out = EMPTY_COMPOSITION;
    for (slot, entry) in out.iter_mut().zip(composition.iter()) {
        if let Some((s, mole_frac)) = entry {
            let mass = mole_frac * (substance_properties(*s).molar_mass_g_per_mol / 1000.0);
            *slot = Some((*s, mass / total_mass));
        }
    }
    out
}

/// Prawo Raoulta: suma ciśnień cząstkowych (p_i = x_i_molowy × p_sat_i(T)).
/// To jest wartość porównywana z lokalnym ciśnieniem, żeby zdecydować "czy
/// mieszanina wrze".
pub fn total_vapor_pressure(composition: &Composition, temperature: f32) -> f32 {
    let mole_fractions = mass_to_mole_fractions(composition);
    mole_fractions
        .iter()
        .filter_map(|e| *e)
        .map(|(s, x)| x * saturation_vapor_pressure(s, temperature))
        .sum()
}

/// Skład pary W RÓWNOWADZE z daną cieczą przy danej temperaturze, w ułamkach
/// MASOWYCH (y_i_molowy = p_i/P_total, przeliczone z powrotem na masowe przed
/// zwróceniem — Composition jest zawsze w jednostkach masowych). To właśnie
/// ten mechanizm wzbogaca parę w składnik bardziej lotny: składnik o niższym
/// punkcie wrzenia ma wyższe p_sat, więc wyższe y_i niż jego x_i w cieczy.
pub fn vapor_equilibrium_composition(composition: &Composition, temperature: f32) -> Composition {
    let mole_fractions = mass_to_mole_fractions(composition);
    let total: f32 = mole_fractions
        .iter()
        .filter_map(|e| *e)
        .map(|(s, x)| x * saturation_vapor_pressure(s, temperature))
        .sum();
    if total <= 0.0 {
        return EMPTY_COMPOSITION;
    }
    let mut vapor_mole = EMPTY_COMPOSITION;
    for (slot, entry) in vapor_mole.iter_mut().zip(mole_fractions.iter()) {
        if let Some((s, x)) = entry {
            let y = x * saturation_vapor_pressure(*s, temperature) / total;
            *slot = Some((*s, y));
        }
    }
    mole_to_mass_fractions(&vapor_mole)
}

/// Temperatura wrzenia mieszaniny przy zadanym ciśnieniu — odwrotność
/// total_vapor_pressure. Brak zamkniętego wzoru dla mieszanin
/// wieloskładnikowych, więc bisekcja: tania (24 iteracje ~ precyzja 2×10⁻⁵K
/// na zakresie 200-600K), stabilna, wystarczająca dla gry przy 60Hz.
pub fn mixture_boiling_temperature(composition: &Composition, target_pressure: f32) -> f32 {
    let mut lo = 150.0f32;
    let mut hi = 700.0f32;
    for _ in 0..24 {
        let mid = (lo + hi) * 0.5;
        if total_vapor_pressure(composition, mid) < target_pressure {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) * 0.5
}

fn weighted_sum(composition: &Composition, f: impl Fn(SubstanceProps) -> f32) -> f32 {
    composition
        .iter()
        .filter_map(|e| *e)
        .map(|(s, frac)| frac * f(substance_properties(s)))
        .sum()
}

pub fn weighted_liquid_specific_heat(composition: &Composition) -> f32 {
    weighted_sum(composition, |p| p.specific_heat_liquid)
}
pub fn weighted_vapor_specific_heat(composition: &Composition) -> f32 {
    weighted_sum(composition, |p| p.specific_heat_vapor)
}
pub fn weighted_latent_heat(composition: &Composition) -> f32 {
    weighted_sum(composition, |p| p.latent_heat_vaporization)
}
/// Zarezerwowane pod przyszłe połączenie z automatem grawitacji (żeby np.
/// zacier o innej gęstości niż czysta woda inaczej tonął/pływał) — świadomie
/// odłożone w kroku 7, `can_displace` wciąż liczy na sztywnej gęstości
/// Material::Water z bazy materiałów, nie na składzie.
#[allow(dead_code)]
pub fn weighted_liquid_density(composition: &Composition) -> f32 {
    weighted_sum(composition, |p| p.density_liquid)
}

/// Proste liniowe mieszanie kolorów ważone ułamkiem masowym — czysto
/// wizualne, żeby gracz WIDZIAŁ, że pula cieczy zmienia skład w miarę
/// odparowywania bardziej lotnego składnika.
pub fn weighted_liquid_color(composition: &Composition) -> [u8; 4] {
    let mut r = 0.0f32;
    let mut g = 0.0f32;
    let mut b = 0.0f32;
    let mut a = 0.0f32;
    for (s, frac) in composition.iter().filter_map(|e| *e) {
        let c = substance_properties(s).base_color_liquid;
        r += frac * c[0] as f32;
        g += frac * c[1] as f32;
        b += frac * c[2] as f32;
        a += frac * c[3] as f32;
    }
    [r as u8, g as u8, b as u8, a as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_water_boils_at_373_15k_at_one_atmosphere() {
        let t = mixture_boiling_temperature(&pure(SubstanceId::Water), P_REF);
        assert!((t - 373.15).abs() < 0.01, "wyszło {t}");
    }

    #[test]
    fn pure_ethanol_boils_below_water_at_one_atmosphere() {
        let t = mixture_boiling_temperature(&pure(SubstanceId::Ethanol), P_REF);
        assert!((t - 351.5).abs() < 0.5, "wyszło {t}");
        assert!(t < 373.15);
    }

    #[test]
    fn mixture_boils_between_the_two_pure_boiling_points() {
        let mix = binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol);
        let t = mixture_boiling_temperature(&mix, P_REF);
        assert!(t > 351.5 && t < 373.15, "wyszło {t}, oczekiwano między 351.5 a 373.15");
    }

    #[test]
    fn vapor_is_enriched_in_the_more_volatile_component() {
        let liquid = binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol);
        let t = mixture_boiling_temperature(&liquid, P_REF);
        let vapor = vapor_equilibrium_composition(&liquid, t);

        let ethanol_in_liquid = liquid.iter().find_map(|e| e.filter(|(s, _)| *s == SubstanceId::Ethanol)).unwrap().1;
        let ethanol_in_vapor = vapor.iter().find_map(|e| e.filter(|(s, _)| *s == SubstanceId::Ethanol)).unwrap().1;

        assert!(
            ethanol_in_vapor > ethanol_in_liquid,
            "para powinna być wzbogacona w etanol (bardziej lotny): ciecz={ethanol_in_liquid}, para={ethanol_in_vapor}"
        );
    }

    #[test]
    fn lower_pressure_lowers_boiling_point() {
        let water = pure(SubstanceId::Water);
        let t_1atm = mixture_boiling_temperature(&water, P_REF);
        let t_vacuum = mixture_boiling_temperature(&water, P_REF * 0.3);
        assert!(t_vacuum < t_1atm, "próżnia powinna obniżać punkt wrzenia: 1atm={t_1atm}, próżnia={t_vacuum}");
    }
}
