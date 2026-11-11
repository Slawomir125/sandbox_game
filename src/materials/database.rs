//! Baza materiałów — przybliżone wartości z tablic fizycznych (rząd wielkości
//! poprawny, nie dane laboratoryjne). Piasek/ściana/drewno to "typowe" wartości
//! dla klasy materiału (suchy piasek kwarcowy / granit / sosna).
//!
//! Punkty wrzenia/topnienia i ciepła utajone NIE są tu trzymane per-materiał —
//! od kroku 7 żyją w materials::composition::SubstanceProps, per-substancja
//! (Water/Ethanol...), co jest ściślej powiązane z faktycznym mechanizmem
//! przejść fazowych (Raoult/Clausius-Clapeyron). Trzymanie ich TU BYŁOBY
//! zdublowanym, martwym kodem — i było, do rewizji po kroku 8.

use super::substance::{Material, MaterialProps};

pub const AMBIENT_TEMPERATURE: f32 = 293.15; // 20°C

/// Liczba wariantów `Material` (dyskryminanty 0..MATERIAL_COUNT, `#[repr(u8)]`).
/// Dodając nowy materiał: dopisz go do `ALL` niżej i zaktualizuj ostatni wariant tutaj.
const MATERIAL_COUNT: usize = Material::Coal as usize + 1;

/// Tablica właściwości liczona w czasie kompilacji — `properties()` jest
/// wołane per komórka w każdej pętli fizyki, więc zwykły odczyt z tablicy
/// zamiast dużego `match` budującego strukturę za każdym razem.
static PROPERTIES_TABLE: [MaterialProps; MATERIAL_COUNT] = {
    const ALL: [Material; MATERIAL_COUNT] = [
        Material::Empty, Material::Sand, Material::Water, Material::Wall,
        Material::Wood, Material::Ash, Material::Rubble, Material::Steam,
        Material::Iron, Material::Copper, Material::Aluminium, Material::SteelPipe,
        Material::PlasticPipe, Material::Ice, Material::LiquidNitrogen, Material::Pump,
        Material::Fire, Material::Gunpowder, Material::Gasoline, Material::Coal,
    ];
    let mut table = [build_properties(Material::Empty); MATERIAL_COUNT];
    let mut i = 0;
    while i < MATERIAL_COUNT {
        assert!(ALL[i] as usize == i);
        table[i] = build_properties(ALL[i]);
        i += 1;
    }
    table
};

#[inline]
pub fn properties(m: Material) -> MaterialProps {
    PROPERTIES_TABLE[m as usize]
}

const fn build_properties(m: Material) -> MaterialProps {
    match m {
        Material::Empty => MaterialProps {
            thermal_conductivity: 0.026,
            specific_heat: 1005.0,
            density: 1.2,
            movable: false,
            is_gas: true,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 28.97, // realna średnia masa molowa powietrza — spójne z R_SPECIFIC_AIR w pressure.rs
            base_color: [18, 20, 26, 255],
        },
        Material::Sand => MaterialProps {
            thermal_conductivity: 0.27,
            specific_heat: 830.0,
            density: 1600.0,
            movable: true,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY, // sypki — nie "pęka", tylko fizycznie się przemieszcza
            molar_mass_g_per_mol: 60.08, // SiO2
            base_color: [219, 193, 110, 255],
        },
        Material::Water => MaterialProps {
            thermal_conductivity: 0.6,
            specific_heat: 4186.0,
            density: 1000.0,
            movable: true,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY, // płyn — to samo co wyżej
            molar_mass_g_per_mol: 18.015,
            base_color: [66, 135, 245, 210],
        },
        Material::Wall => MaterialProps {
            thermal_conductivity: 2.8,
            specific_heat: 790.0,
            density: 2700.0,
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            // Wartość dobrana pod skalę ciśnień, jakie ten (uproszczony,
            // niedźwiękowy) solver faktycznie generuje — patrz komentarz
            // przy inject_shockwave w world/grid.rs.
            destruction_threshold_pa: 1500.0,
            molar_mass_g_per_mol: 0.0, // mieszanina (kwarc+skaleń+mika) — brak pojedynczej masy molowej
            base_color: [90, 90, 100, 255],
        },
        Material::Wood => MaterialProps {
            thermal_conductivity: 0.15,
            specific_heat: 1700.0,
            density: 600.0,
            movable: false,
            is_gas: false,
            flammable: true,
            ignition_temperature: 600.0,       // ~327°C, uproszczone
            fuel_energy_density: 15_000_000.0, // ~15 MJ/kg — realnie zużywane od tej rewizji (patrz simulation/heat.rs)
            oxygen_required_per_kg_fuel: 1.3,  // rząd wielkości ze spalania celulozy
            destruction_threshold_pa: 500.0,  // słabsze strukturalnie niż kamień — pęka przy słabszym uderzeniu
            molar_mass_g_per_mol: 162.0, // masa molowa jednostki powtarzalnej celulozy — orientacyjnie dla mieszaniny
            base_color: [120, 78, 42, 255],
        },
        Material::Ash => MaterialProps {
            thermal_conductivity: 0.1,
            specific_heat: 880.0,
            density: 400.0,
            movable: true, // luźny, sypki materiał — powinien opadać jak piasek (poprawka z kroku 2)
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY, // sypki, jak piasek — nie "pęka"
            molar_mass_g_per_mol: 0.0, // mieszanina
            base_color: [60, 58, 55, 255],
        },
        Material::Rubble => MaterialProps {
            thermal_conductivity: 1.0, // niżej niż lity Wall — luźne okruchy z kieszeniami powietrza
            specific_heat: 800.0,
            density: 1800.0, // gruz jest mniej gęsty niż lity kamień (upakowanie z pustkami)
            movable: true,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY, // już zniszczone — nie ma co dalej łamać
            molar_mass_g_per_mol: 0.0,
            base_color: [110, 105, 100, 255],
        },
        Material::Steam => MaterialProps {
            thermal_conductivity: 0.025, // rząd wielkości jak dla powietrza
            specific_heat: 2080.0,       // realna wartość dla pary wodnej
            density: 0.59, // ρ=PM/(RT) przy 373.15K, 1atm — mniej gęsta niż powietrze (dlatego też się unosi)
            movable: false, // gaz — porusza się polem velocity (is_gas), nie automatem grawitacji
            is_gas: true,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 18.015,
            base_color: [225, 228, 232, 130], // blady, półprzezroczysty — wygląd mgły/pary
        },
        Material::Iron => MaterialProps {
            thermal_conductivity: 80.0, // realna wartość dla żelaza/stali węglowej
            specific_heat: 450.0,
            density: 7874.0,
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            // Metal jest ciągliwy, nie kruchy jak skała — realnie ugina się
            // zamiast pękać. Uproszczone tu jako bardzo wysoki próg (dużo
            // powyżej tego, co generuje nasz solver — patrz kalibracja przy
            // Wall) zamiast osobnego modelu odkształceń plastycznych.
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 55.845,
            base_color: [140, 138, 132, 255],
        },
        Material::Copper => MaterialProps {
            thermal_conductivity: 401.0,
            specific_heat: 385.0,
            density: 8960.0,
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 63.546,
            base_color: [184, 115, 51, 255],
        },
        Material::Aluminium => MaterialProps {
            thermal_conductivity: 237.0,
            specific_heat: 900.0,
            density: 2700.0,
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 26.98,
            base_color: [200, 210, 220, 255],
        },
        Material::SteelPipe => MaterialProps {
            thermal_conductivity: 50.0,
            specific_heat: 490.0,
            density: 7850.0,
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 55.845,
            base_color: [75, 80, 90, 255],
        },
        Material::PlasticPipe => MaterialProps {
            thermal_conductivity: 0.2,
            specific_heat: 1800.0,
            density: 1200.0,
            movable: false,
            is_gas: false,
            flammable: true,
            ignition_temperature: 570.0,
            fuel_energy_density: 40_000_000.0,
            oxygen_required_per_kg_fuel: 1.5,
            destruction_threshold_pa: 300.0,
            molar_mass_g_per_mol: 0.0,
            base_color: [240, 230, 200, 255],
        },
        Material::Ice => MaterialProps {
            thermal_conductivity: 2.2,
            specific_heat: 2090.0,
            density: 917.0,
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: 400.0,
            molar_mass_g_per_mol: 18.015,
            base_color: [185, 225, 250, 220],
        },
        Material::LiquidNitrogen => MaterialProps {
            thermal_conductivity: 0.14,
            specific_heat: 2042.0,
            density: 808.0,
            movable: true,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 28.014,
            base_color: [120, 210, 240, 200],
        },
        Material::Pump => MaterialProps {
            thermal_conductivity: 50.0,
            specific_heat: 490.0,
            density: 7850.0,
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 0.0,
            base_color: [60, 180, 100, 255],
        },
        Material::Fire => MaterialProps {
            thermal_conductivity: 0.05,
            specific_heat: 1200.0,
            density: 0.4, // lżejsze od powietrza → silny wypór, unosi się szybko
            movable: false,
            is_gas: true,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 28.97,
            base_color: [255, 120, 20, 255], // jasnopomarańczowy — override w cell_color
        },
        Material::Gunpowder => MaterialProps {
            thermal_conductivity: 0.2,
            specific_heat: 1000.0,
            density: 1700.0,
            movable: false, // sypki, ale dla uproszczenia nieruchomy (nie opada jak piasek)
            is_gas: false,
            flammable: true,
            ignition_temperature: 430.0, // łatwo się zapala (157°C)
            fuel_energy_density: 3_500_000.0, // 3.5 MJ/kg — mniej niż drewno/węgiel ale błyskawiczne
            oxygen_required_per_kg_fuel: 0.0, // samoizolujący — zawiera własny utleniacz
            destruction_threshold_pa: 400.0,
            molar_mass_g_per_mol: 0.0,
            base_color: [90, 80, 65, 255], // ciemnobrązowoszary
        },
        Material::Gasoline => MaterialProps {
            thermal_conductivity: 0.12,
            specific_heat: 2200.0,
            density: 700.0, // lżejsza od wody → unosi się (can_displace obsłuży to automatycznie)
            movable: true,
            is_gas: false,
            flammable: true,
            ignition_temperature: 480.0, // autoignition, ok. 247°C
            fuel_energy_density: 44_000_000.0, // 44 MJ/kg — bardzo energia-gęsta
            oxygen_required_per_kg_fuel: 3.5, // C8H18 + ok. 15.1 O2 (masowo ~3.5×)
            destruction_threshold_pa: f32::INFINITY,
            molar_mass_g_per_mol: 114.0, // C8H18
            base_color: [235, 215, 140, 180], // żółtawoprzezroczysta
        },
        Material::Coal => MaterialProps {
            thermal_conductivity: 0.26,
            specific_heat: 710.0,
            density: 1400.0,
            movable: false,
            is_gas: false,
            flammable: true,
            ignition_temperature: 700.0, // trudniejszy do zapalenia niż drewno
            fuel_energy_density: 30_000_000.0, // 30 MJ/kg — sporo więcej niż drewno 15 MJ
            oxygen_required_per_kg_fuel: 2.67, // C + O2 → CO2; masa: 12+32=44, ale spalamy 12g→32g O2
            destruction_threshold_pa: 1200.0,
            molar_mass_g_per_mol: 12.01, // C
            base_color: [30, 28, 25, 255], // niemal czarny
        },
    }
}

/// Kolor materiału z podbarwieniem od żaru — czysto wizualna wskazówka dla gracza,
/// NIE prawdziwe promieniowanie ciała doskonale czarnego (to opcjonalne w sekcji 4,
/// dopiero jeśli w ogóle wejdzie).
pub fn color_for(material: Material, temperature: f32) -> [u8; 4] {
    tint_with_heat(properties(material).base_color, temperature)
}

/// To samo podbarwienie od żaru, ale dla DOWOLNEGO koloru bazowego — używane
/// gdy bazowy kolor nie pochodzi wprost z bazy materiałów, tylko ze składu
/// mieszaniny (krok 7, `composition::weighted_liquid_color`).
pub fn tint_with_heat(base: [u8; 4], temperature: f32) -> [u8; 4] {
    let t = ((temperature - AMBIENT_TEMPERATURE) / (1800.0 - AMBIENT_TEMPERATURE)).clamp(0.0, 1.0);
    if t <= 0.0 {
        return base;
    }
    let (r, g, b) = if t < 0.6 {
        let k = t / 0.6;
        (
            lerp(base[0] as f32, 255.0, k),
            lerp(base[1] as f32, 140.0, k),
            lerp(base[2] as f32, 20.0, k),
        )
    } else {
        let k = (t - 0.6) / 0.4;
        (255.0, lerp(140.0, 255.0, k), lerp(20.0, 230.0, k))
    };
    [r as u8, g as u8, b as u8, base[3]]
}

/// Podbarwia kolor komórki powietrza dymem — czysto wizualne, skala znormalizowana
/// do gęstości O2 w otoczeniu (żeby nie wprowadzać kolejnej dowolnej stałej).
pub fn tint_with_smoke(color: [u8; 4], smoke_density: f32, visual_scale: f32) -> [u8; 4] {
    if smoke_density <= 0.0 {
        return color;
    }
    let s = (smoke_density / visual_scale).clamp(0.0, 1.0);
    [
        lerp(color[0] as f32, 40.0, s) as u8,
        lerp(color[1] as f32, 40.0, s) as u8,
        lerp(color[2] as f32, 45.0, s) as u8,
        color[3],
    ]
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
