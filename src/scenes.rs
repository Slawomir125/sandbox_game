//! Sceny referencyjne (krok 6, M6): jednocylindrowe silniki czterosuwowe
//! zbudowane wyłącznie z tych samych klocków, którymi dysponuje gracz
//! (materiały, bryły, więzy, reguły automatyki). Służą jako dowód działania
//! fizyki i testy akceptacyjne; gracz buduje własne.
//!
//! Wspólny układ (komórka = 5 cm):
//! - cylinder pionowy, średnica 20 komórek (1 m), skok 24 (1.2 m),
//!   korbowód 36 komórek, wał w (120.5, 200),
//! - koło zamachowe z czopem korby (bryła na przegubie ze światem, z
//!   tarciem łożyska), tłok (bryła na prowadnicy, tarcie pierścieni),
//!   korbowód (więz odległości),
//! - głowica z zaworem dolotowym i wydechowym, kanały do atmosfery,
//! - układ paliwowy: odpowietrzany zbiornik → przewód grawitacyjny →
//!   pompowtryskiwacz,
//! - "ECU": reguły automatyki na czujniku kąta wału o okresie 720°
//!   (wałek rozrządu), z regulatorem obrotów (wtrysk tylko poniżej
//!   limitu — jak w starych silnikach stacjonarnych "hit-and-miss") i
//!   rozrusznikiem (silnik przegubu wału poniżej 40 obr/min).

use crate::materials::Material;
use crate::simulation::automation::{Actuator, AutomationRule, Gate, Sensor, ThresholdMode};
use crate::simulation::rotating_body::RotatingBodyCellSpec;
use crate::world::grid::Grid;

/// Szerokość świata scen silnika = szerokość widoku (silnik na środku, x = 120,5);
/// dalsze pole powietrza tylko kosztowałoby czas solvera gazu.
pub const WORLD_W: usize = 240;
pub const WORLD_H: usize = 270;

/// Wynik budowy sceny silnika: siatka + indeksy kluczowych elementów.
#[allow(dead_code)] // piston/crank_joint/starter_rule — używane przez testy akceptacyjne
pub struct EngineScene {
    pub grid: Grid,
    pub flywheel: usize,
    pub piston: usize,
    pub crank_joint: usize,
    /// Indeks reguły rozrusznika (testy mogą ją usunąć po rozruchu).
    pub starter_rule: usize,
    pub camera: (isize, isize),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Ignition {
    /// Benzyna, wtrysk do kanału dolotowego, zapłon iskrowy.
    Spark,
    /// Olej napędowy, wtrysk bezpośredni pod koniec sprężania, samozapłon
    /// (świeca żarowa grzeje komorę tylko przy rozruchu).
    Compression,
}

const CX: f32 = 120.5;
const CY: f32 = 200.0;
const CRANK_R: f32 = 12.0;
const ROD_L: f32 = 36.0;
const BORE_X0: usize = 111; // wnętrze cylindra x = 111..=130
const BORE_W: usize = 20;
/// Regulator obrotów: wtrysk tylko poniżej tej prędkości.
const MAX_RPM: f32 = 300.0;
/// Obciążenie wału (silnik "napędza hamulec"): moment tarcia łożyska [N·m].
/// Z obciążeniem silnik zapala prawie w każdym cyklu przy ~300 obr/min.
const CRANK_LOAD_NM: f32 = 600.0;

fn rect(g: &mut Grid, x0: usize, y0: usize, x1: usize, y1: usize, m: Material) {
    for y in y0..=y1 {
        for x in x0..=x1 {
            g.set_material(x, y, m);
        }
    }
}

fn rule(sensor: Sensor, mode: ThresholdMode, threshold: f32, actuator: Actuator, gate: Option<Gate>) -> AutomationRule {
    AutomationRule { sensor, threshold, mode, actuator, gate, enabled: true }
}

pub fn engine_otto() -> EngineScene {
    build_engine(Ignition::Spark)
}

pub fn engine_diesel() -> EngineScene {
    build_engine(Ignition::Compression)
}

pub fn build_engine(ignition: Ignition) -> EngineScene {
    let mut g = Grid::new(WORLD_W, WORLD_H);
    let steel = Material::SteelPipe;
    for x in 0..WORLD_W {
        g.set_material(x, WORLD_H - 1, Material::Wall);
    }

    // Tłok w GMP: górna krawędź na y = 150.
    let tdc_pin_y = CY - CRANK_R - ROD_L; // 152
    let piston_top_tdc = tdc_pin_y - 2.0; // 150

    // Głowica: przestrzeń sprężania nad tłokiem w GMP.
    //  Otto: 5 wierszy (+½) → stopień sprężania ≈ 5.4.
    //  Diesel: 1 wiersz (+½) → ≈ 17.
    let chamber_rows: usize = match ignition {
        Ignition::Spark => 5,
        Ignition::Compression => 1,
    };
    let head_bottom = piston_top_tdc as usize - chamber_rows - 1; // ostatni wiersz głowicy
    let head_top = head_bottom - 3;

    // Ścianki cylindra (3 komórki grubości) od głowicy do dołu tulei.
    rect(&mut g, BORE_X0 - 3, head_top, BORE_X0 - 1, 181, steel);
    rect(&mut g, BORE_X0 + BORE_W, head_top, BORE_X0 + BORE_W + 2, 181, steel);
    // Głowica.
    rect(&mut g, BORE_X0 - 3, head_top, BORE_X0 + BORE_W + 2, head_bottom, steel);

    // Zawory (grupy przez całą grubość głowicy) i kanały do atmosfery.
    let intake_x = (BORE_X0 + 2, BORE_X0 + 5);
    let exhaust_x = (BORE_X0 + 14, BORE_X0 + 17);
    rect(&mut g, intake_x.0, head_top, intake_x.1, head_bottom, Material::Valve);
    rect(&mut g, exhaust_x.0, head_top, exhaust_x.1, head_bottom, Material::Valve);
    let duct_top = 100;
    for (x0, x1) in [intake_x, exhaust_x] {
        rect(&mut g, x0 - 1, duct_top, x0 - 1, head_top - 1, steel);
        rect(&mut g, x1 + 1, duct_top, x1 + 1, head_top - 1, steel);
    }

    // Zapłon: świeca w głowicy (Otto) albo świeca żarowa + wtryskiwacz w
    // głowicy (Diesel).
    let plug = (BORE_X0 + 9, head_bottom);
    let mut fuel_tank_material = Material::Gasoline;
    let injector;
    match ignition {
        Ignition::Spark => {
            g.set_material(plug.0, plug.1, Material::SparkPlug);
            // Wtrysk do kanału dolotowego (lewa ścianka kanału).
            injector = (intake_x.0 - 1, 125usize);
        }
        Ignition::Compression => {
            fuel_tank_material = Material::Diesel;
            // Wtryskiwacz w głowicy nad komorą, zasilanie od góry.
            injector = (BORE_X0 + 10, head_bottom);
        }
    }
    g.set_material(injector.0, injector.1, Material::Injector);

    // Układ paliwowy: zbiornik nad przewodem, przewód pionowy do komórki
    // zasilającej wtryskiwacz.
    let (supply_x, supply_y) = match ignition {
        Ignition::Spark => (injector.0 - 1, injector.1),
        Ignition::Compression => (injector.0, injector.1 - 1),
    };
    let pipe_top = 81;
    // Ścianki przewodu (x±1), dno pod komórką zasilającą (Otto).
    for y in pipe_top..=supply_y {
        for x in [supply_x - 1, supply_x + 1] {
            if g.material_at(x, y) == Material::Empty {
                g.set_material(x, y, steel);
            }
        }
    }
    if ignition == Ignition::Spark {
        // Dno przewodu na całej szerokości (ciecz spływa też po skosie).
        for x in supply_x - 1..=supply_x {
            g.set_material(x, supply_y + 1, steel);
        }
    }
    // Zbiornik 8×10 z odpowietrzeniem w pokrywie.
    let (tx0, tx1, ty0, ty1) = (supply_x - 7, supply_x, 70usize, 79usize);
    rect(&mut g, tx0 - 1, ty0 - 1, tx1 + 1, ty0 - 1, steel);
    g.set_material(tx0, ty0 - 1, Material::Empty); // odpowietrzenie
    rect(&mut g, tx0 - 1, ty0, tx0 - 1, ty1 + 1, steel);
    rect(&mut g, tx1 + 1, ty0, tx1 + 1, ty1 + 1, steel);
    for x in tx0 - 1..tx1 {
        g.set_material(x, ty1 + 1, steel);
    }
    rect(&mut g, tx0, ty0, tx1, ty1, fuel_tank_material);
    for y in ty1 + 1..=supply_y {
        g.set_material(supply_x, y, fuel_tank_material);
    }

    // Koło zamachowe z czopem korby: tarcza R = 14 komórek.
    let mut fly_cells = Vec::new();
    for wy in (CY as i32 - 15)..=(CY as i32 + 15) {
        for wx in 104..=137i32 {
            let (dx, dy) = (wx as f32 - CX, wy as f32 - CY);
            if dx * dx + dy * dy <= 14.0 * 14.0 {
                fly_cells.push(RotatingBodyCellSpec { dx: wx, dy: wy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
            }
        }
    }
    let flywheel = g.spawn_rotating_body(0.0, 0.0, fly_cells).expect("koło zamachowe");
    let crank_joint = g.add_revolute_joint(None, flywheel, (CX, CY), None, CRANK_LOAD_NM).expect("łożysko wału");

    // Tłok 20×4 komórki, środek masy na sworzniu.
    let mut piston_cells = Vec::new();
    for dx in 0..BORE_W as i32 {
        for dy in 0..4 {
            piston_cells.push(RotatingBodyCellSpec { dx, dy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
        }
    }
    let piston = g
        .spawn_rotating_body(BORE_X0 as f32, tdc_pin_y - 1.5, piston_cells)
        .expect("tłok");
    g.add_prismatic_joint(None, piston, (CX, tdc_pin_y), (0.0, 1.0), None, 300.0).expect("prowadnica tłoka");
    g.add_distance_joint(Some(flywheel), (CX, CY - CRANK_R), piston, (CX, tdc_pin_y)).expect("korbowód");

    // ECU.
    let angle = Sensor::BodyAngle { body: flywheel, period_deg: 720.0 };
    let rpm = Sensor::BodyRpm { body: flywheel };
    let governor = Some(Gate { sensor: rpm, threshold: MAX_RPM, mode: ThresholdMode::ActivateBelow });
    let starter_rule = 0;
    g.add_automation_rule(rule(
        rpm,
        ThresholdMode::ActivateBelow,
        40.0,
        Actuator::JointMotor { joint: crank_joint, speed_rad_s: 6.0, max_torque: 20_000.0 },
        // Rozrusznik tylko przez pierwsze 8 s (jak przytrzymany kluczyk) —
        // potem zdławiony albo bez paliwa silnik naprawdę staje.
        Some(Gate { sensor: Sensor::Time, threshold: 8.0, mode: ThresholdMode::ActivateBelow }),
    ));
    g.add_automation_rule(rule(
        angle,
        ThresholdMode::Window { from: 700.0, to: 200.0 },
        0.0,
        Actuator::Valve { x: intake_x.0, y: head_bottom },
        None,
    ));
    g.add_automation_rule(rule(
        angle,
        ThresholdMode::Window { from: 500.0, to: 20.0 },
        0.0,
        Actuator::Valve { x: exhaust_x.0, y: head_bottom },
        None,
    ));
    match ignition {
        Ignition::Spark => {
            g.add_automation_rule(rule(
                angle,
                ThresholdMode::Window { from: 10.0, to: 160.0 },
                0.0,
                // 4 mm²: ok. stechiometryczna mieszanka w cylindrze (1 mm² dawało
                // φ ≈ 0,3 — zbyt ubogo, płomień od iskry gasł).
                Actuator::Injector { x: injector.0, y: injector.1, nozzle_area_mm2: 4.0, rail_pressure_bar: 3.0 },
                governor,
            ));
            g.add_automation_rule(rule(
                angle,
                ThresholdMode::Window { from: 330.0, to: 355.0 },
                0.0,
                Actuator::Spark { x: plug.0, y: plug.1 },
                None,
            ));
        }
        Ignition::Compression => {
            g.add_automation_rule(rule(
                angle,
                ThresholdMode::Window { from: 345.0, to: 380.0 },
                0.0,
                Actuator::Injector { x: injector.0, y: injector.1, nozzle_area_mm2: 0.3, rail_pressure_bar: 400.0 },
                governor,
            ));
            // Świeca żarowa przy rozruchu (zimne ścianki odbierają ciepło
            // sprężonemu powietrzu).
            g.add_automation_rule(rule(
                rpm,
                ThresholdMode::ActivateBelow,
                60.0,
                Actuator::Heater { x: plug.0, y: head_bottom + 1, radius: 1, power_watts: 3000.0 },
                None,
            ));
        }
    }

    EngineScene { grid: g, flywheel, piston, crank_joint, starter_rule, camera: (0, 80) }
}

/// Rozmiar świata piaskownicy (bez sceny referencyjnej).
pub const SANDBOX_W: usize = 480;
pub const SANDBOX_H: usize = 270;

/// Pusty świat z podłogą.
pub fn empty_world(w: usize, h: usize) -> Grid {
    let mut g = Grid::new(w, h);
    for x in 0..w {
        g.set_material(x, h - 1, Material::Wall);
    }
    g
}

/// Świat startowy: podłoga + mała zautomatyzowana destylarnia (zacier z
/// grzałką sterowaną termostatem) jako przykład reguły automatyki.
pub fn sandbox_world() -> Grid {
    use crate::materials::composition::binary_mix;
    use crate::materials::SubstanceId;
    let (w, h) = (SANDBOX_W, SANDBOX_H);
    let mut g = empty_world(w, h);
    let (sx, sy) = (20usize, h - 4);
    for dx in 0..6 {
        g.set_material(sx + dx, sy, Material::Wall);
    }
    g.paint_liquid_mixture((sx + 3) as isize, (sy - 1) as isize, 2, binary_mix(SubstanceId::Water, 0.7, SubstanceId::Ethanol));
    g.add_automation_rule(rule(
        Sensor::Temperature { x: sx + 3, y: sy - 1 },
        ThresholdMode::ActivateBelow,
        368.0,
        Actuator::Heater { x: sx + 3, y: sy - 1, radius: 2, power_watts: 6000.0 },
        None,
    ));
    g
}

/// Koło zębate: tarcza o promieniu `r` + zęby (komórki na promieniu r+1 co
/// ~3 komórki obwodu). Zwraca indeks bryły.
fn gear_body(g: &mut Grid, cx: i32, cy: i32, r: i32, material: Material) -> usize {
    let mut cells = Vec::new();
    for dy in -(r + 1)..=(r + 1) {
        for dx in -(r + 1)..=(r + 1) {
            let d2 = dx * dx + dy * dy;
            let tooth = {
                let a = (dy as f32).atan2(dx as f32);
                let teeth = ((std::f32::consts::TAU * r as f32) / 3.0).round().max(6.0);
                ((a / std::f32::consts::TAU * teeth).rem_euclid(1.0)) < 0.5
            };
            if d2 <= r * r || (d2 <= (r + 1) * (r + 1) && tooth) {
                cells.push(RotatingBodyCellSpec { dx: cx + dx, dy: cy + dy, material, temperature: 293.15, fuel_fraction: 0.0 });
            }
        }
    }
    g.spawn_rotating_body(0.0, 0.0, cells).expect("koło zębate")
}

fn block_body(g: &mut Grid, x0: i32, y0: i32, w: i32, h: i32, material: Material) -> usize {
    let mut cells = Vec::new();
    for dy in 0..h {
        for dx in 0..w {
            cells.push(RotatingBodyCellSpec { dx: x0 + dx, dy: y0 + dy, material, temperature: 293.15, fuel_fraction: 0.0 });
        }
    }
    g.spawn_rotating_body(0.0, 0.0, cells).expect("bryła")
}

/// Demo mechanizmów (tylko części gracza): silnik → mała zębatka → duża
/// (redukcja, odwrócony kierunek) → pasek ze sprzęgłem (włącza się po 4 s)
/// → szybkie koło pasowe; zębatka z listwą podnosząca ciężar; ciężarek na
/// sprężynie.
pub fn mechanisms_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (240usize, 135usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    let tau = std::f32::consts::TAU;
    // Przekładnia zębata: napędowa R=6 i duża R=14, zazębione.
    let small = gear_body(&mut g, 40, 60, 6, Material::Iron);
    let big = gear_body(&mut g, 40 + 6 + 14 + 2, 60, 14, Material::Copper);
    let pin_small = g.add_revolute_joint(None, small, (40.0, 60.0), None, 5.0).expect("oś");
    g.add_revolute_joint(None, big, (62.0, 60.0), None, 20.0).expect("oś");
    let ratio = -g.body_radius_cells(small) / g.body_radius_cells(big);
    g.add_gear_joint(small, big, ratio).expect("zębatki");
    // Silnik napędowy: stale włączony regułą (czas > 0).
    g.add_automation_rule(rule(
        Sensor::Time,
        ThresholdMode::ActivateAbove,
        0.0,
        Actuator::JointMotor { joint: pin_small, speed_rad_s: 60.0 * tau / 60.0, max_torque: 4000.0 },
        None,
    ));
    // Pasek: duża zębatka → koło pasowe R=5 daleko w prawo, przez sprzęgło.
    let pulley = gear_body(&mut g, 140, 60, 5, Material::Aluminium);
    g.add_revolute_joint(None, pulley, (140.0, 60.0), None, 2.0).expect("oś");
    let belt_ratio = g.body_radius_cells(big) / g.body_radius_cells(pulley);
    let belt = g.add_gear_joint(big, pulley, belt_ratio).expect("pasek");
    g.set_joint_engaged(belt, false);
    g.add_automation_rule(rule(Sensor::Time, ThresholdMode::ActivateAbove, 4.0, Actuator::Clutch { joint: belt }, None));
    // Podnośnik: zębatka R=6 z silnikiem, listwa pionowa na prowadnicy z
    // ciężarem; ograniczony moment — staje i trzyma, gdy listwa dojdzie do
    // ogranicznika.
    let jack = gear_body(&mut g, 190, 90, 6, Material::Iron);
    let jack_pin = g.add_revolute_joint(None, jack, (190.0, 90.0), None, 50.0).expect("oś");
    let rack = block_body(&mut g, 198, 60, 3, 50, Material::Iron);
    let (rx, ry, _, _) = g.body_kinematics(rack).unwrap();
    g.add_prismatic_joint(None, rack, (rx, ry), (0.0, 1.0), Some((-0.8, 0.4)), 50.0).expect("prowadnica");
    g.add_rack_joint(jack, rack, (0.0, 1.0), (197.0, 90.0)).expect("listwa");
    let load = block_body(&mut g, 194, 56, 11, 4, Material::Iron);
    g.add_weld_joint(Some(rack), load).expect("ciężar");
    g.add_automation_rule(rule(
        Sensor::Time,
        ThresholdMode::ActivateAbove,
        1.0,
        Actuator::JointMotor { joint: jack_pin, speed_rad_s: -1.0, max_torque: 6000.0 },
        None,
    ));
    // Ciężarek na sprężynie zawieszony na wsporniku.
    for x in 96..=110 {
        g.set_material(x, 20, steel);
    }
    let bob = block_body(&mut g, 100, 44, 6, 6, Material::Iron);
    g.add_spring_joint(None, (103.0, 21.0), bob, (102.5, 44.0), 3000.0, 30.0).expect("sprężyna");
    // Podłoga pod całością już jest (empty_world); wsporniki osi dla oka.
    for (x, y) in [(40, 60), (62, 60), (140, 60), (190, 90)] {
        for yy in y + 2..h - 1 {
            if g.material_at(x, yy) == Material::Empty && yy > y + 16 {
                g.set_material(x, yy, steel);
            }
        }
    }
    (g, (0, 0))
}
