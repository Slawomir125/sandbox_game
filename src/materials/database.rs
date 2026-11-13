//! Baza materiałów — przybliżone wartości z tablic fizycznych (rząd wielkości
//! poprawny, nie dane laboratoryjne). Piasek/ściana/drewno to "typowe" wartości
//! dla klasy materiału (suchy piasek kwarcowy / granit / sosna).
//!
//! Punkty wrzenia, ciśnienia pary i ciepła parowania cieczy NIE są tu
//! trzymane — żyją w `simulation::species` (dane substancji lotnych), bo są
//! częścią modelu przemian fazowych gaz/ciecz/mgła.

use super::substance::{Material, MaterialProps};

pub const AMBIENT_TEMPERATURE: f32 = 293.15; // 20°C

/// Liczba wariantów `Material` (dyskryminanty 0..MATERIAL_COUNT, `#[repr(u8)]`).
/// Dodając nowy materiał: dopisz go do `ALL` niżej i zaktualizuj ostatni wariant tutaj.
const MATERIAL_COUNT: usize = Material::BodyVoid as usize + 1;

/// Tablica właściwości liczona w czasie kompilacji — `properties()` jest
/// wołane per komórka w każdej pętli fizyki, więc zwykły odczyt z tablicy
/// zamiast dużego `match` budującego strukturę za każdym razem.
static PROPERTIES_TABLE: [MaterialProps; MATERIAL_COUNT] = {
    const ALL: [Material; MATERIAL_COUNT] = [
        Material::Empty, Material::Sand, Material::Water, Material::Wall,
        Material::Wood, Material::Ash, Material::Rubble, Material::Iron,
        Material::Copper, Material::Aluminium, Material::SteelPipe, Material::PlasticPipe,
        Material::Ice, Material::LiquidNitrogen, Material::Pump, Material::Gunpowder,
        Material::Gasoline, Material::Coal, Material::Diesel, Material::Valve,
        Material::ValveOpen, Material::SparkPlug, Material::Injector,
        Material::CheckValve, Material::CheckValveOpen, Material::BodyVoid,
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
            destruction_threshold_pa: 70_000.0, // ~70 kPa — mur/kamień (tablice skutków nadciśnienia)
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
            destruction_threshold_pa: 20_000.0, // ~20 kPa — deski/konstrukcje drewniane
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
            base_color: [110, 105, 100, 255],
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
            destruction_threshold_pa: 10_000.0,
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
            destruction_threshold_pa: 15_000.0,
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
            base_color: [60, 180, 100, 255],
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
            destruction_threshold_pa: 15_000.0,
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
            destruction_threshold_pa: 40_000.0,
            base_color: [30, 28, 25, 255], // niemal czarny
        },
        Material::Diesel => MaterialProps {
            thermal_conductivity: 0.13,
            specific_heat: 2050.0,
            density: 832.0,
            movable: true,
            is_gas: false,
            flammable: true,
            ignition_temperature: 483.0, // samozapłon ok. 210°C
            fuel_energy_density: 43_000_000.0,
            oxygen_required_per_kg_fuel: 3.47, // C12H26 + 18.5 O2
            destruction_threshold_pa: f32::INFINITY,
            base_color: [200, 160, 60, 200], // bursztynowa
        },
        Material::Valve => MaterialProps {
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
            base_color: [70, 95, 125, 255], // stalowoniebieski
        },
        Material::ValveOpen => MaterialProps {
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
            base_color: [120, 160, 200, 255], // jaśniejszy — otwarty kanał
        },
        Material::CheckValve => MaterialProps {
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
            base_color: [150, 120, 60, 255], // mosiądz
        },
        Material::CheckValveOpen => MaterialProps {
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
            base_color: [210, 180, 110, 255], // jaśniejszy mosiądz — otwarty
        },
        Material::BodyVoid => MaterialProps {
            // Pusta objętość (bez masy własnej) — własności powietrza, żeby
            // przewodzenie ciepła pozostało skończone.
            thermal_conductivity: 0.026,
            specific_heat: 1005.0,
            density: 1.2,
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            base_color: [40, 70, 120, 255], // ciemna woda
        },
        Material::SparkPlug => MaterialProps {
            thermal_conductivity: 20.0,
            specific_heat: 800.0,
            density: 3000.0, // ceramika (izolator) + stal
            movable: false,
            is_gas: false,
            flammable: false,
            ignition_temperature: f32::INFINITY,
            fuel_energy_density: 0.0,
            oxygen_required_per_kg_fuel: 0.0,
            destruction_threshold_pa: f32::INFINITY,
            base_color: [235, 235, 225, 255], // biała ceramika
        },
        Material::Injector => MaterialProps {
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
            base_color: [190, 150, 70, 255], // mosiądz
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

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
