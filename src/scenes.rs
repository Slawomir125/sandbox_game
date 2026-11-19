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
    /// Sprężarka: dolot z powietrza, wylot do zamkniętego zbiornika, cykl 360°.
    Pump,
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

/// Części jednego cylindra (moduł silnika).
pub struct CylinderParts {
    pub flywheel: usize,
    pub piston: usize,
    pub crank_joint: usize,
}

/// Okno kątowe przesunięte o fazę cyklu (zawija w 720°).
fn shifted(from: f32, to: f32, phase: f32) -> ThresholdMode {
    ThresholdMode::Window { from: (from + phase).rem_euclid(720.0), to: (to + phase).rem_euclid(720.0) }
}

/// Moduł cylindra: tuleja, głowica z zaworami i kanałami, układ paliwowy,
/// tarcza korby z czopem, tłok z korbowodem i reguły rozrządu ("ECU").
/// `dx` — przesunięcie w poziomie [komórki], `crank_deg` — położenie czopu
/// korby względem GMP przy kącie tarczy 0, `cycle_deg` — faza w cyklu 720°
/// (kolejność zapłonów w silniku wielocylindrowym).
pub fn build_cylinder(g: &mut Grid, dx: isize, crank_deg: f32, cycle_deg: f32, ignition: Ignition) -> CylinderParts {
    let steel = Material::SteelPipe;
    let ox = |x: usize| (x as isize + dx) as usize;
    let bx0: usize = ox(BORE_X0);
    let cx = CX + dx as f32;

    // Tłok w GMP: górna krawędź na y = 150.
    let tdc_pin_y = CY - CRANK_R - ROD_L; // 152
    let piston_top_tdc = tdc_pin_y - 2.0; // 150

    // Głowica: przestrzeń sprężania nad tłokiem w GMP.
    //  Otto: 5 wierszy (+½) → stopień sprężania ≈ 5.4.
    //  Diesel: 1 wiersz (+½) → ≈ 17.
    let chamber_rows: usize = match ignition {
        Ignition::Spark => 5,
        Ignition::Compression | Ignition::Pump => 1,
    };
    let head_bottom = piston_top_tdc as usize - chamber_rows - 1; // ostatni wiersz głowicy
    let head_top = head_bottom - 3;

    // Ścianki cylindra (3 komórki grubości) od głowicy do dołu tulei.
    rect(g, bx0 - 3, head_top, bx0 - 1, 181, steel);
    rect(g, bx0 + BORE_W, head_top, bx0 + BORE_W + 2, 181, steel);
    // Głowica.
    rect(g, bx0 - 3, head_top, bx0 + BORE_W + 2, head_bottom, steel);

    // Zawory (grupy przez całą grubość głowicy) i kanały do atmosfery.
    let intake_x = (bx0 + 2, bx0 + 5);
    let exhaust_x = (bx0 + 14, bx0 + 17);
    rect(g, intake_x.0, head_top, intake_x.1, head_bottom, Material::Valve);
    rect(g, exhaust_x.0, head_top, exhaust_x.1, head_bottom, Material::Valve);
    let duct_top = 100;
    for (x0, x1) in [intake_x, exhaust_x] {
        rect(g, x0 - 1, duct_top, x0 - 1, head_top - 1, steel);
        rect(g, x1 + 1, duct_top, x1 + 1, head_top - 1, steel);
    }
    if ignition == Ignition::Pump {
        return build_compressor_cylinder(g, cx, bx0, crank_deg, intake_x, exhaust_x, head_bottom, tdc_pin_y);
    }

    // Zapłon: świeca w głowicy (Otto) albo świeca żarowa + wtryskiwacz w
    // głowicy (Diesel).
    let plug = (bx0 + 9, head_bottom);
    let mut fuel_tank_material = Material::Gasoline;
    let injector;
    match ignition {
        Ignition::Spark => {
            g.set_material(plug.0, plug.1, Material::SparkPlug);
            // Wtrysk do kanału dolotowego (lewa ścianka kanału).
            injector = (intake_x.0 - 1, 125usize);
        }
        _ => {
            fuel_tank_material = Material::Diesel;
            // Wtryskiwacz w głowicy nad komorą, zasilanie od góry.
            injector = (bx0 + 10, head_bottom);
        }
    }
    g.set_material(injector.0, injector.1, Material::Injector);

    // Układ paliwowy: zbiornik nad przewodem, przewód pionowy do komórki
    // zasilającej wtryskiwacz.
    let (supply_x, supply_y) = match ignition {
        Ignition::Spark => (injector.0 - 1, injector.1),
        _ => (injector.0, injector.1 - 1),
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
    rect(g, tx0 - 1, ty0 - 1, tx1 + 1, ty0 - 1, steel);
    g.set_material(tx0, ty0 - 1, Material::Empty); // odpowietrzenie
    rect(g, tx0 - 1, ty0, tx0 - 1, ty1 + 1, steel);
    rect(g, tx1 + 1, ty0, tx1 + 1, ty1 + 1, steel);
    for x in tx0 - 1..tx1 {
        g.set_material(x, ty1 + 1, steel);
    }
    rect(g, tx0, ty0, tx1, ty1, fuel_tank_material);
    for y in ty1 + 1..=supply_y {
        g.set_material(supply_x, y, fuel_tank_material);
    }

    let parts = cylinder_bodies(g, cx, bx0, crank_deg, tdc_pin_y);
    let CylinderParts { flywheel, piston, crank_joint } = parts;
    let _ = (piston, crank_joint);
    // ECU.
    let angle = Sensor::BodyAngle { body: flywheel, period_deg: 720.0 };
    let rpm = Sensor::BodyRpm { body: flywheel };
    let governor = Some(Gate { sensor: rpm, threshold: MAX_RPM, mode: ThresholdMode::ActivateBelow });
    g.add_automation_rule(rule(
        angle,
        shifted(700.0, 200.0, cycle_deg),
        0.0,
        Actuator::Valve { x: intake_x.0, y: head_bottom },
        None,
    ));
    g.add_automation_rule(rule(
        angle,
        shifted(500.0, 20.0, cycle_deg),
        0.0,
        Actuator::Valve { x: exhaust_x.0, y: head_bottom },
        None,
    ));
    match ignition {
        Ignition::Spark => {
            g.add_automation_rule(rule(
                angle,
                shifted(10.0, 160.0, cycle_deg),
                0.0,
                // 4 mm²: ok. stechiometryczna mieszanka w cylindrze (1 mm² dawało
                // φ ≈ 0,3 — zbyt ubogo, płomień od iskry gasł).
                Actuator::Injector { x: injector.0, y: injector.1, nozzle_area_mm2: 4.0, rail_pressure_bar: 3.0, dose_g: 0.0 },
                governor,
            ));
            g.add_automation_rule(rule(
                angle,
                shifted(330.0, 355.0, cycle_deg),
                0.0,
                Actuator::Spark { x: plug.0, y: plug.1 },
                None,
            ));
        }
        _ => {
            g.add_automation_rule(rule(
                angle,
                shifted(345.0, 380.0, cycle_deg),
                0.0,
                Actuator::Injector { x: injector.0, y: injector.1, nozzle_area_mm2: 0.3, rail_pressure_bar: 400.0, dose_g: 0.0 },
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

    CylinderParts { flywheel, piston, crank_joint }
}

/// Koło zamachowe (tarcza R = 14 komórek) na łożysku ze światem w (cx, CY),
/// z tarciem łożyska jako obciążeniem wału. Zwraca (bryła, przegub).
fn flywheel_on_bearing(g: &mut Grid, cx: f32) -> (usize, usize) {
    let mut fly_cells = Vec::new();
    for wy in (CY as i32 - 15)..=(CY as i32 + 15) {
        for wx in (cx as i32 - 17)..=(cx as i32 + 17) {
            let (ddx, ddy) = (wx as f32 - cx, wy as f32 - CY);
            if ddx * ddx + ddy * ddy <= 14.0 * 14.0 {
                fly_cells.push(RotatingBodyCellSpec { dx: wx, dy: wy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
            }
        }
    }
    let flywheel = g.spawn_rotating_body(0.0, 0.0, fly_cells).expect("koło zamachowe");
    let crank_joint = g.add_revolute_joint(None, flywheel, (cx, CY), None, CRANK_LOAD_NM).expect("łożysko wału");
    (flywheel, crank_joint)
}

/// Tarcza korby z czopem, tłok, prowadnica i korbowód cylindra.
fn cylinder_bodies(g: &mut Grid, cx: f32, bx0: usize, crank_deg: f32, _tdc_pin_y: f32) -> CylinderParts {
    let (flywheel, crank_joint) = flywheel_on_bearing(g, cx);

    // Tłok 20×4 komórki, środek masy na sworzniu.
    let mut piston_cells = Vec::new();
    for dx in 0..BORE_W as i32 {
        for dy in 0..4 {
            piston_cells.push(RotatingBodyCellSpec { dx, dy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
        }
    }
    // Czop korby przesunięty o `crank_deg`; tłok tam, gdzie wypada korbowód.
    let c = crank_deg.to_radians();
    let pin = (cx + CRANK_R * c.sin(), CY - CRANK_R * c.cos());
    let piston_pin_y = pin.1 - (ROD_L * ROD_L - (pin.0 - cx).powi(2)).sqrt();
    let piston = g
        .spawn_rotating_body(bx0 as f32, piston_pin_y - 1.5, piston_cells)
        .expect("tłok");
    g.add_prismatic_joint(None, piston, (cx, piston_pin_y), (0.0, 1.0), None, 300.0).expect("prowadnica tłoka");
    g.add_distance_joint(Some(flywheel), pin, piston, (cx, piston_pin_y)).expect("korbowód");

    CylinderParts { flywheel, piston, crank_joint }
}

/// Cylinder sprężarki (bez paliwa): samoczynne zawory zwrotne zamiast
/// rozrządu — ssący przepuszcza w dół (do cylindra), tłoczny w górę (do
/// zbiornika). Otwierają się same od różnicy ciśnień, jak zaworki płytkowe.
fn build_compressor_cylinder(g: &mut Grid, cx: f32, bx0: usize, crank_deg: f32, intake_x: (usize, usize), exhaust_x: (usize, usize), head_bottom: usize, tdc_pin_y: f32) -> CylinderParts {
    let parts = cylinder_bodies(g, cx, bx0, crank_deg, tdc_pin_y);
    for y in head_bottom - 3..=head_bottom {
        for x in intake_x.0..=intake_x.1 {
            g.set_material(x, y, Material::CheckValve);
            g.set_pump_direction(x, y, 2);
        }
        for x in exhaust_x.0..=exhaust_x.1 {
            g.set_material(x, y, Material::CheckValve);
            g.set_pump_direction(x, y, 3);
        }
    }
    parts
}

/// Rozrusznik: silnik przegubu wału poniżej 40 obr/min, tylko przez
/// pierwsze 8 s (jak przytrzymany kluczyk). Zwraca indeks reguły.
fn add_starter(g: &mut Grid, flywheel: usize, crank_joint: usize, torque: f32) -> usize {
    g.add_automation_rule(rule(
        Sensor::BodyRpm { body: flywheel },
        ThresholdMode::ActivateBelow,
        40.0,
        Actuator::JointMotor { joint: crank_joint, speed_rad_s: 6.0, max_torque: torque },
        Some(Gate { sensor: Sensor::Time, threshold: 8.0, mode: ThresholdMode::ActivateBelow }),
    ));
    g.automation_rules().len() - 1
}

fn engine_world() -> Grid {
    let mut g = Grid::new(WORLD_W, WORLD_H);
    for x in 0..WORLD_W {
        g.set_material(x, WORLD_H - 1, Material::Wall);
    }
    g
}

pub fn build_engine(ignition: Ignition) -> EngineScene {
    let mut g = engine_world();
    let starter_rule = 0;
    // Rozrusznik jako reguła 0 (testy go usuwają) — przegub powstaje w module,
    // więc najpierw moduł, potem reguła przeniesiona na początek listy.
    let parts = build_cylinder(&mut g, 0, 0.0, 0.0, ignition);
    let mut rules: Vec<AutomationRule> = g.automation_rules().to_vec();
    while !g.automation_rules().is_empty() {
        g.remove_automation_rule(0);
    }
    add_starter(&mut g, parts.flywheel, parts.crank_joint, 20_000.0);
    for r in rules.drain(..) {
        g.add_automation_rule(r);
    }
    EngineScene { grid: g, flywheel: parts.flywheel, piston: parts.piston, crank_joint: parts.crank_joint, starter_rule, camera: (0, 80) }
}

/// Rzędowy silnik 4-cylindrowy z tych samych modułów: tarcze korb
/// sprzężone 1:1 łańcuchem (wał korbowy), czopy 0°/180°/180°/0°, kolejność
/// zapłonów 1-3-4-2 (fazy cyklu 0/540/180/360).
pub fn engine_inline4() -> EngineScene {
    let mut g = engine_world();
    let layout = [(-45isize, 0.0f32, 0.0f32), (-15, 180.0, 540.0), (15, 180.0, 180.0), (45, 0.0, 360.0)];
    let parts: Vec<CylinderParts> = layout.iter().map(|&(dx, crank, cycle)| build_cylinder(&mut g, dx, crank, cycle, Ignition::Spark)).collect();
    for w in parts.windows(2) {
        g.add_gear_joint(w[0].flywheel, w[1].flywheel, 1.0).expect("łańcuch wału");
    }
    let starter_rule = add_starter(&mut g, parts[0].flywheel, parts[0].crank_joint, 60_000.0);
    EngineScene { grid: g, flywheel: parts[0].flywheel, piston: parts[0].piston, crank_joint: parts[0].crank_joint, starter_rule, camera: (0, 80) }
}

/// Silnik napędzający maszynę: jednocylindrowy Otto + pasek z koła
/// zamachowego do obciążonego koła roboczego, sprzęgany regułą CLUTCH
/// powyżej 220 obr/min (rozłącza się, gdy obroty spadną).
pub fn engine_with_clutch() -> EngineScene {
    let mut sc = build_engine(Ignition::Spark);
    let g = &mut sc.grid;
    let mut cells = Vec::new();
    let (mx, my, r) = (200i32, 200i32, 18i32);
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                let m = if dx * dx + dy * dy >= (r - 2) * (r - 2) || dx.abs() <= 1 || dy.abs() <= 1 { Material::Iron } else { Material::Aluminium };
                cells.push(RotatingBodyCellSpec { dx: mx + dx, dy: my + dy, material: m, temperature: 293.15, fuel_fraction: 0.0 });
            }
        }
    }
    let machine = g.spawn_rotating_body(0.0, 0.0, cells).expect("koło robocze");
    g.add_revolute_joint(None, machine, (mx as f32, my as f32), None, 400.0).expect("oś maszyny");
    let ratio = g.body_radius_cells(sc.flywheel) / g.body_radius_cells(machine);
    let belt = g.add_gear_joint(sc.flywheel, machine, ratio).expect("pasek");
    g.set_joint_engaged(belt, false);
    g.add_automation_rule(rule(Sensor::BodyRpm { body: sc.flywheel }, ThresholdMode::ActivateAbove, 220.0, Actuator::Clutch { joint: belt }, None));
    sc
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

// ── Kolejne dema (z części gracza) ───────────────────────────────────────

/// Zbiornik paliwa nad komórką zasilającą wtryskiwacza (x, supply_y):
/// zbiornik 8×10 z odpowietrzeniem w rzędach 70..79, przewód w dół.
/// Wspólny układ paliwowy: odpowietrzany zbiornik nad wałem, pion do
/// poziomego rozdzielacza (wiersz 82) i piony do komórek zasilających
/// wtryskiwacze w kolumnach `drops` (dno pionu w wierszu `supply_y`).
/// Wszystko wypełnione benzyną; ciecz spływa grawitacyjnie.
fn shared_fuel_line(g: &mut Grid, drops: &[usize], supply_y: usize) {
    let steel = Material::SteelPipe;
    let fuel = Material::Gasoline;
    let mid = CX as usize; // 120
    let row = 82usize;
    let (x_lo, x_hi) = (*drops.iter().min().unwrap(), *drops.iter().max().unwrap());
    // Zbiornik 24×12 (x 108..131, y 62..73) z odpowietrzeniem w pokrywie.
    let (tx0, tx1, ty0, ty1) = (mid - 12, mid + 11, 62usize, 73usize);
    rect(g, tx0 - 1, ty0 - 1, tx1 + 1, ty0 - 1, steel);
    g.set_material(tx0, ty0 - 1, Material::Empty);
    rect(g, tx0 - 1, ty0, tx0 - 1, ty1 + 1, steel);
    rect(g, tx1 + 1, ty0, tx1 + 1, ty1 + 1, steel);
    rect(g, tx0 - 1, ty1 + 1, tx1 + 1, ty1 + 1, steel);
    rect(g, tx0, ty0, tx1, ty1, fuel);
    // Pion ze zbiornika do rozdzielacza.
    rect(g, mid - 1, ty1 + 1, mid - 1, row - 1, steel);
    rect(g, mid + 1, ty1 + 1, mid + 1, row - 1, steel);
    rect(g, mid, ty1 + 1, mid, row - 1, fuel);
    // Rozdzielacz: kanał w wierszu `row`, ścianki nad i pod.
    rect(g, x_lo - 1, row - 1, x_hi + 1, row - 1, steel);
    rect(g, x_lo - 1, row + 1, x_hi + 1, row + 1, steel);
    rect(g, x_lo - 1, row, x_lo - 1, row, steel);
    rect(g, x_hi + 1, row, x_hi + 1, row, steel);
    g.set_material(mid, row - 1, fuel);
    rect(g, x_lo, row, x_hi, row, fuel);
    // Piony do wtryskiwaczy.
    for &x in drops {
        rect(g, x - 1, row + 1, x - 1, supply_y, steel);
        rect(g, x + 1, row + 1, x + 1, supply_y, steel);
        rect(g, x, row + 1, x, supply_y, fuel);
    }
}

fn fuel_tank_and_line(g: &mut Grid, supply_x: usize, supply_y: usize, fuel: Material) {
    let steel = Material::SteelPipe;
    for y in 81..=supply_y {
        for x in [supply_x - 1, supply_x + 1] {
            if g.material_at(x, y) == Material::Empty {
                g.set_material(x, y, steel);
            }
        }
    }
    let (tx0, tx1, ty0, ty1) = (supply_x - 7, supply_x, 70usize, 79usize);
    rect(g, tx0 - 1, ty0 - 1, tx1 + 1, ty0 - 1, steel);
    g.set_material(tx0, ty0 - 1, Material::Empty);
    rect(g, tx0 - 1, ty0, tx0 - 1, ty1 + 1, steel);
    rect(g, tx1 + 1, ty0, tx1 + 1, ty1 + 1, steel);
    for x in tx0 - 1..tx1 {
        g.set_material(x, ty1 + 1, steel);
    }
    rect(g, tx0, ty0, tx1, ty1, fuel);
    for y in ty1 + 1..=supply_y {
        g.set_material(supply_x, y, fuel);
    }
}

/// Silnik V2 (90°, układ "L"): cylinder pionowy i poziomy na wspólnym
/// czopie korby. Kąt między cylindrami 90° → zapłony co 270° i 450°.
pub fn engine_v2() -> EngineScene {
    let mut sc = build_engine(Ignition::Spark);
    let fly = sc.flywheel;
    // Cylinder poziomy (w lewo od wału) na wspólnym czopie korby (u góry
    // przy kącie 0); GMP przy kącie wału 270° (czop w lewo).
    horizontal_cylinder(&mut sc.grid, fly, false, (CX, CY - CRANK_R), 270.0, true, 4.0, 0.0);
    // Dwa cylindry: większe obciążenie wału.
    let g = &mut sc.grid;
    g.set_joint_friction(sc.crank_joint, 2.0 * CRANK_LOAD_NM);
    sc.camera = (0, 120);
    sc
}

/// Silnik bokser: dwa poziome cylindry Otto naprzeciw siebie, czopy korby
/// przesunięte o 180° (tłoki poruszają się lustrzanie — siły bezwładności
/// się znoszą). Oba tłoki są w GMP przy kącie wału 270°; zapłony na
/// przemian co 360° (fazy 270° i 630° w cyklu 720°).
pub fn engine_boxer() -> EngineScene {
    let mut g = engine_world();
    let (flywheel, crank_joint) = flywheel_on_bearing(&mut g, CX);
    let starter_rule = add_starter(&mut g, flywheel, crank_joint, 20_000.0);
    // Wtrysk z dawką 6 g na cykl (jak pompa wtryskowa): ta sama mieszanka
    // przy każdych obrotach. Przy wtrysku ciągłym przez okno (V2: 4 mm²)
    // dawka maleje z obrotami — przy ~500 obr/min φ ≈ 0,3 i silnik gubi
    // zapłony. Dysza 16 mm² zdąży podać dawkę w oknie 150° przy ~650 obr/min.
    let (noz, dose) = (16.0, 6.0);
    let piston = horizontal_cylinder(&mut g, flywheel, false, (CX, CY - CRANK_R), 270.0, false, noz, dose);
    horizontal_cylinder(&mut g, flywheel, true, (CX, CY + CRANK_R), 630.0, false, noz, dose);
    // Jeden zbiornik i jedna linia paliwa do obu wtryskiwaczy (x 45 i 195).
    shared_fuel_line(&mut g, &[45, 2 * CX as usize - 45], 190);
    g.set_joint_friction(crank_joint, 2.0 * CRANK_LOAD_NM);
    EngineScene { grid: g, flywheel, piston, crank_joint, starter_rule, camera: (0, 120) }
}

/// Poziomy cylinder Otto przy wale (lewy; `right` — lustrzane odbicie
/// względem osi wału): tuleja w rzędach 190..209, głowica z zaworami,
/// kanały do atmosfery, wtrysk do kanału dolotowego ze zbiornikiem, świeca,
/// tłok na prowadnicy z korbowodem do czopu `pin` koła zamachowego `fly`
/// i reguły rozrządu z fazą `phase` (kąt wału w cyklu 720°, przy którym
/// tłok jest w GMP sprężania). `own_fuel` — własny zbiornik i przewód nad
/// wtryskiwaczem (inaczej zasilanie z `shared_fuel_line`), `nozzle_mm2` —
/// przekrój dyszy wtryskiwacza. Zwraca indeks tłoka.
#[allow(clippy::too_many_arguments)]
fn horizontal_cylinder(g: &mut Grid, fly: usize, right: bool, pin: (f32, f32), phase: f32, own_fuel: bool, nozzle_mm2: f32, dose_g: f32) -> usize {
    let steel = Material::SteelPipe;
    // Lustro komórek względem osi wału x = CX (120,5): x → 240 − x.
    let mx = |x: usize| if right { (2.0 * CX) as usize - 1 - x } else { x };
    let mrect = |g: &mut Grid, x0: usize, y0: usize, x1: usize, y1: usize, m: Material| {
        let (a, b) = (mx(x0), mx(x1));
        rect(g, a.min(b), y0, a.max(b), y1, m);
    };
    let (y0, y1) = (190usize, 209usize);
    let (head_x0, head_x1) = (61usize, 64usize);
    let open_end = 101usize;
    mrect(g, head_x0, y0 - 3, open_end, y0 - 1, steel);
    mrect(g, head_x0, y1 + 1, open_end, y1 + 3, steel);
    mrect(g, head_x0, y0 - 3, head_x1, y1 + 3, steel);
    let intake = (192usize, 195usize);
    let exhaust = (204usize, 207usize);
    mrect(g, head_x0, intake.0, head_x1, intake.1, Material::Valve);
    mrect(g, head_x0, exhaust.0, head_x1, exhaust.1, Material::Valve);
    for (r0, r1) in [intake, exhaust] {
        mrect(g, 30, r0 - 1, head_x0 - 1, r0 - 1, steel);
        mrect(g, 30, r1 + 1, head_x0 - 1, r1 + 1, steel);
    }
    let plug = (mx(head_x1), 200usize);
    g.set_material(plug.0, plug.1, Material::SparkPlug);
    // Wtryskiwacz w górnej ściance kanału dolotowego, zasilanie z góry.
    let injector = (mx(45), intake.0 - 1);
    g.set_material(injector.0, injector.1, Material::Injector);
    if own_fuel {
        fuel_tank_and_line(g, injector.0, injector.1 - 1, Material::Gasoline);
    }
    // Tłok poziomy; korbowód od czopu do sworznia na wewnętrznej stronie.
    let pin_y = (y0 + y1) as f32 / 2.0;
    let reach = (ROD_L * ROD_L - (pin.1 - pin_y).powi(2)).sqrt();
    let px = if right { pin.0 + reach } else { pin.0 - reach };
    let mut cells = Vec::new();
    for dxp in 0..4 {
        for dyp in 0..(y1 - y0 + 1) as i32 {
            cells.push(RotatingBodyCellSpec { dx: dxp, dy: dyp, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
        }
    }
    let left_x = if right { px - 2.5 } else { px - 1.5 };
    let piston = g.spawn_rotating_body(left_x, y0 as f32, cells).expect("tłok poziomy");
    g.add_prismatic_joint(None, piston, (px, pin_y), (1.0, 0.0), None, 300.0).expect("prowadnica");
    g.add_distance_joint(Some(fly), pin, piston, (px, pin_y)).expect("korbowód");
    let angle = Sensor::BodyAngle { body: fly, period_deg: 720.0 };
    let governor = Some(Gate { sensor: Sensor::BodyRpm { body: fly }, threshold: MAX_RPM, mode: ThresholdMode::ActivateBelow });
    let valve_x = mx(head_x0);
    g.add_automation_rule(rule(angle, shifted(700.0, 200.0, phase), 0.0, Actuator::Valve { x: valve_x, y: intake.0 }, None));
    g.add_automation_rule(rule(angle, shifted(500.0, 20.0, phase), 0.0, Actuator::Valve { x: valve_x, y: exhaust.0 }, None));
    g.add_automation_rule(rule(
        angle,
        shifted(10.0, 160.0, phase),
        0.0,
        Actuator::Injector { x: injector.0, y: injector.1, nozzle_area_mm2: nozzle_mm2, rail_pressure_bar: 3.0, dose_g },
        governor,
    ));
    g.add_automation_rule(rule(angle, shifted(330.0, 355.0, phase), 0.0, Actuator::Spark { x: plug.0, y: plug.1 }, None));
    piston
}

/// Sprężarka tłokowa napędzana silnikiem: pasek ze sprzęgłem z koła
/// zamachowego do tarczy sprężarki; sprzęgło włącza się, gdy silnik
/// pracuje (> 200 obr/min) i ciśnienie w zbiorniku < 4 bar (presostat).
pub fn engine_compressor() -> EngineScene {
    let mut g = engine_world();
    let steel = Material::SteelPipe;
    let engine = build_cylinder(&mut g, -55, 0.0, 0.0, Ignition::Spark);
    let mut rules: Vec<AutomationRule> = g.automation_rules().to_vec();
    while !g.automation_rules().is_empty() {
        g.remove_automation_rule(0);
    }
    let starter_rule = add_starter(&mut g, engine.flywheel, engine.crank_joint, 20_000.0);
    for r in rules.drain(..) {
        g.add_automation_rule(r);
    }
    g.set_joint_friction(engine.crank_joint, 150.0);
    let pump = build_cylinder(&mut g, 55, 0.0, 0.0, Ignition::Pump);
    g.set_joint_friction(pump.crank_joint, 50.0);
    // Zbiornik powietrza nad kanałem tłocznym (kanał x 180..183 kończy się na y=100).
    let (tx0, tx1, ty0, ty1) = (175usize, 226usize, 50usize, 99usize);
    rect(&mut g, tx0, ty0, tx1, ty0, steel);
    rect(&mut g, tx0, ty0, tx0, ty1, steel);
    rect(&mut g, tx1, ty0, tx1, ty1, steel);
    for x in tx0..=tx1 {
        if !(180..=183).contains(&x) {
            g.set_material(x, ty1, steel);
        }
    }
    // Pasek 2:1 — sprężarka kręci się o połowę wolniej (połowa momentu na wale).
    let belt = g.add_gear_joint(engine.flywheel, pump.flywheel, 0.5).expect("pasek");
    g.set_joint_engaged(belt, false);
    g.add_automation_rule(rule(
        Sensor::Pressure { x: 200, y: 70 },
        ThresholdMode::ActivateBelow,
        4.0e5,
        Actuator::Clutch { joint: belt },
        Some(Gate { sensor: Sensor::BodyRpm { body: engine.flywheel }, threshold: 200.0, mode: ThresholdMode::ActivateAbove }),
    ));
    EngineScene { grid: g, flywheel: engine.flywheel, piston: engine.piston, crank_joint: engine.crank_joint, starter_rule, camera: (0, 60) }
}

/// Wiatrak: wentylatory dmuchają kanałem na dolną połowę wirnika z
/// łopatkami; pasek przenosi obroty (×4) na koło robocze.
pub fn windmill_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (240usize, 135usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    let (rcx, rcy) = (120i32, 58i32);
    // Wirnik: piasta R=3 + 4 łopatki 2×13 (drewno — lekki).
    let mut cells = Vec::new();
    let add = |x: i32, y: i32, cells: &mut Vec<RotatingBodyCellSpec>| {
        if !cells.iter().any(|c| c.dx == x && c.dy == y) {
            cells.push(RotatingBodyCellSpec { dx: x, dy: y, material: Material::Wood, temperature: 293.15, fuel_fraction: 0.0 });
        }
    };
    for dy in -3..=3 {
        for dx in -3..=3 {
            if dx * dx + dy * dy <= 9 {
                add(rcx + dx, rcy + dy, &mut cells);
            }
        }
    }
    for k in 1..=16 {
        for t in 0..2 {
            add(rcx + k, rcy + t - 1, &mut cells);
            add(rcx - k, rcy - t, &mut cells);
            add(rcx + t - 1, rcy - k, &mut cells);
            add(rcx - t, rcy + k, &mut cells);
        }
    }
    let rotor = g.spawn_rotating_body(0.0, 0.0, cells).expect("wirnik");
    let (ox, oy, _, _) = g.body_kinematics(rotor).unwrap();
    g.add_revolute_joint(None, rotor, (ox, oy), None, 0.3).expect("oś wirnika");
    // Kanał z wentylatorami kierujący wiatr na dolne łopatki.
    let (cy0, cy1) = (rcy as usize + 2, rcy as usize + 16);
    rect(&mut g, 80, cy0 - 1, 101, cy0 - 1, steel);
    rect(&mut g, 80, cy1 + 1, 101, cy1 + 1, steel);
    // Dmuchawa: siłownik FAN (reguła stale aktywna) wymusza 40 m/s w kole
    // r=7 w kanale — strumień uderza w dolne łopatki.
    g.add_automation_rule(rule(
        Sensor::Time,
        ThresholdMode::ActivateAbove,
        -1.0,
        Actuator::Pump { x: 90, y: (cy0 + cy1) / 2, radius: 6, vx: 40.0, vy: 0.0 },
        None,
    ));
    // Koło robocze za paskiem.
    let pulley = gear_body(&mut g, 200, 58, 5, Material::Aluminium);
    g.add_revolute_joint(None, pulley, (200.0, 58.0), None, 0.05).expect("oś");
    g.add_gear_joint(rotor, pulley, 4.0).expect("pasek");
    (g, (0, 0))
}

/// Koło wodne nasiębierne: woda z górnego zbiornika spływa rynną na
/// czerpaki po prawej stronie koła; ciężar wody w czerpakach kręci koło,
/// woda wylewa się u dołu do basenu. Bez reguł — tylko ciecz i bryła.
pub fn water_wheel_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (200usize, 150usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    let water = Material::Water;
    let (cx, cy) = (120.0f32, 86.0f32);
    // Koło: pełny bęben R=12, 8 łopatek do R=20, na końcu każdej krawędź od
    // strony spływu wody — płytkie czerpaki przy obwodzie.
    let mut cells: Vec<RotatingBodyCellSpec> = Vec::new();
    let mut add = |x: i32, y: i32| {
        if !cells.iter().any(|c| c.dx == x && c.dy == y) {
            cells.push(RotatingBodyCellSpec { dx: x, dy: y, material: Material::Wood, temperature: 293.15, fuel_fraction: 0.0 });
        }
    };
    for dy in -12..=12 {
        for dx in -12..=12 {
            if dx * dx + dy * dy <= 144 {
                add(cx as i32 + dx, cy as i32 + dy);
            }
        }
    }
    for k in 0..8 {
        let a = k as f32 * std::f32::consts::FRAC_PI_4;
        let (ux, uy) = (a.cos(), a.sin());
        // Kierunek "za łopatką" przy obrocie zgodnym z ruchem wskazówek
        // (y w dół): tam leży woda.
        let (tx, ty) = (uy, -ux);
        let mut r = 11.0;
        while r <= 20.0 {
            for t in [-0.5f32, 0.5] {
                add((cx + ux * r + tx * t).round() as i32, (cy + uy * r + ty * t).round() as i32);
            }
            r += 0.5;
        }
        let mut t = 0.0;
        while t <= 5.0 {
            for rr in [19.5f32, 20.5] {
                add((cx + ux * rr + tx * t).round() as i32, (cy + uy * rr + ty * t).round() as i32);
            }
            t += 0.5;
        }
    }
    let wheel = g.spawn_rotating_body(0.0, 0.0, cells).expect("koło");
    let (ox, oy, _, _) = g.body_kinematics(wheel).unwrap();
    g.add_revolute_joint(None, wheel, (ox, oy), None, 0.3).expect("oś koła");
    // Górny zbiornik x 10..90, y 10..50, wylot przy dnie w prawej ścianie.
    rect(&mut g, 10, 50, 90, 50, steel);
    rect(&mut g, 10, 10, 10, 50, steel);
    rect(&mut g, 90, 10, 90, 45, steel);
    rect(&mut g, 11, 14, 89, 49, water);
    // Rynna: dno y = 50 do x = 134, otwór w dnie x 135..138 (nad czerpakami
    // po prawej stronie koła), ścianka na końcu.
    rect(&mut g, 90, 50, 134, 50, steel);
    rect(&mut g, 139, 40, 139, 50, steel);
    // Basen pod kołem.
    rect(&mut g, 60, 140, 190, 140, steel);
    rect(&mut g, 60, 115, 60, 140, steel);
    rect(&mut g, 190, 115, 190, 140, steel);
    (g, (0, 0))
}

/// Siłownik pneumatyczny: zbiornik sprężonego powietrza (2 bar) → zawór
/// zasilający → pionowy cylinder; tłok z ciężarem (~260 kg) na prowadnicy.
/// Reguły: zasilanie otwarte od 1 do 6 s, dopóki tłok nie dojdzie do góry
/// (czujnik położenia); po 6 s zawór spustowy wypuszcza powietrze i ciężar
/// opada.
pub fn pneumatic_actuator_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (200usize, 150usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    // Zbiornik x 10..60, y 30..120.
    let (tx0, tx1, ty0, ty1) = (10usize, 60usize, 30usize, 120usize);
    rect(&mut g, tx0, ty0, tx1, ty0, steel);
    rect(&mut g, tx0, ty1, tx1, ty1, steel);
    rect(&mut g, tx0, ty0, tx0, ty1, steel);
    rect(&mut g, tx1, ty0, tx1, ty1, steel);
    let air = crate::simulation::species::air_state(2.0e5, 293.15);
    for y in ty0 + 1..ty1 {
        for x in tx0 + 1..tx1 {
            g.set_gas_state(x, y, air, 293.15);
        }
    }
    // Cylinder: ścianki x = 99 i x = 122 (średnica 22), dno y = 125, góra
    // otwarta (y < 40). Rura zasilająca (y 112..115) z zaworem w ściance
    // zbiornika, rura spustowa z zaworem po prawej.
    let (py0, py1) = (112usize, 115usize);
    rect(&mut g, 99, 40, 99, 125, steel);
    rect(&mut g, 122, 40, 122, 125, steel);
    rect(&mut g, 99, 125, 122, 125, steel);
    rect(&mut g, tx1, py0 - 1, 99, py0 - 1, steel);
    rect(&mut g, tx1, py1 + 1, 99, py1 + 1, steel);
    rect(&mut g, 122, py0 - 1, 140, py0 - 1, steel);
    rect(&mut g, 122, py1 + 1, 140, py1 + 1, steel);
    for y in py0..=py1 {
        g.set_material(tx1, y, Material::Valve);
        g.set_material(99, y, Material::Empty);
        g.set_material(122, y, Material::Empty);
        g.set_material(124, y, Material::Valve);
    }
    // Tłok z ciężarem: żelazo 22×12 komórek (y 96..107), prowadnica
    // pionowa, skok do 50 komórek w górę.
    let piston = block_body(&mut g, 100, 96, 22, 12, Material::Iron);
    let (_, py, _, _) = g.body_kinematics(piston).unwrap();
    g.add_prismatic_joint(None, piston, (110.5, py), (0.0, 1.0), Some((-2.5, 0.0)), 50.0).expect("prowadnica");
    let top = py - 40.0;
    g.add_automation_rule(rule(
        Sensor::BodyPositionY { body: piston },
        ThresholdMode::ActivateAbove,
        top,
        Actuator::Valve { x: tx1, y: py0 },
        Some(Gate { sensor: Sensor::Time, threshold: 0.0, mode: ThresholdMode::Window { from: 1.0, to: 6.0 } }),
    ));
    g.add_automation_rule(rule(Sensor::Time, ThresholdMode::ActivateAbove, 6.0, Actuator::Valve { x: 124, y: py0 }, None));
    (g, (0, 0))
}

/// Pompa wody (tłokowa): silnik kręci korbą, tłok wypiera wodę z komory
/// wypełnionej aż do niego i zasysa ją z powrotem. W dnie komory dwa zawory
/// zwrotne: ssący (w górę) z rury zanurzonej w dolnym zbiorniku i tłoczny
/// (w dół) do kanału z pionem do górnego zbiornika. Bez reguł rozrządu.
pub fn water_pump_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (210usize, 200usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    let water = Material::Water;
    let (cx, cy, r_crank, rod) = (99.5f32, 40.0f32, 12.0f32, 36.0f32);
    // Koło korby R = 14 z czopem.
    let mut cells = Vec::new();
    for wy in (cy as i32 - 15)..=(cy as i32 + 15) {
        for wx in (cx as i32 - 16)..=(cx as i32 + 17) {
            let (dx, dy) = (wx as f32 - cx, wy as f32 - cy);
            if dx * dx + dy * dy <= 14.0 * 14.0 {
                cells.push(RotatingBodyCellSpec { dx: wx, dy: wy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
            }
        }
    }
    let crank = g.spawn_rotating_body(0.0, 0.0, cells).expect("korba");
    let crank_joint = g.add_revolute_joint(None, crank, (cx, cy), None, 50.0).expect("łożysko");
    // Tłok 20×4 (komórki 90..109), sworzeń w dolnym położeniu korby.
    let pin = (cx, cy + r_crank);
    let piston_y = pin.1 + rod;
    let piston = block_body(&mut g, 90, piston_y as i32 - 2, 20, 4, Material::Iron);
    g.add_prismatic_joint(None, piston, (cx, piston_y), (0.0, 1.0), None, 50.0).expect("prowadnica");
    g.add_distance_joint(Some(crank), pin, piston, (cx, piston_y)).expect("korbowód");
    // Cylinder z komorą: ścianki x 87..89 i 110..112, dno y = 150.
    rect(&mut g, 87, 60, 89, 150, steel);
    rect(&mut g, 110, 60, 112, 150, steel);
    rect(&mut g, 87, 150, 159, 150, steel);
    rect(&mut g, 90, piston_y as usize + 2, 109, 149, water);
    // Zawór ssący (w górę) i rura ssąca do dolnego zbiornika.
    for x in 92..=95 {
        g.set_material(x, 150, Material::CheckValve);
        g.set_pump_direction(x, 150, 3);
    }
    rect(&mut g, 91, 151, 91, 175, steel);
    rect(&mut g, 96, 151, 96, 175, steel);
    rect(&mut g, 92, 151, 95, 175, water);
    // Dolny zbiornik (otwarty).
    rect(&mut g, 30, 190, 150, 190, steel);
    rect(&mut g, 30, 160, 30, 190, steel);
    rect(&mut g, 150, 160, 150, 190, steel);
    for y in 165..190 {
        for x in 31..150 {
            if !(91..=96).contains(&x) || y > 175 {
                g.set_material(x, y, water);
            }
        }
    }
    // Zawór tłoczny (w dół) do kanału pod komorą, kanał w prawo, pion w górę.
    for x in 104..=107 {
        g.set_material(x, 150, Material::CheckValve);
        g.set_pump_direction(x, 150, 2);
    }
    rect(&mut g, 103, 151, 103, 155, steel);
    rect(&mut g, 103, 155, 164, 155, steel);
    rect(&mut g, 159, 5, 159, 150, steel);
    rect(&mut g, 164, 30, 164, 155, steel);
    rect(&mut g, 104, 151, 163, 154, water);
    rect(&mut g, 160, 110, 163, 150, water);
    // Górny zbiornik: dno y = 30 na prawo od pionu.
    rect(&mut g, 164, 30, 205, 30, steel);
    rect(&mut g, 205, 5, 205, 30, steel);
    // Napęd: silnik na łożysku korby (reguła zawsze aktywna).
    g.add_automation_rule(rule(
        Sensor::Time,
        ThresholdMode::ActivateAbove,
        -1.0,
        Actuator::JointMotor { joint: crank_joint, speed_rad_s: 2.0, max_torque: 20_000.0 },
        None,
    ));
    (g, (0, 0))
}

// ── Silnik Wankla ────────────────────────────────────────────────────────

/// Środek wału mimośrodowego, promień tworzący (środek wirnika → wierzchołek)
/// i mimośród [komórki]. K = R/e = 6, jak w silnikach Mazdy (≈ 6–7).
const WK_O: (i32, i32) = (120, 148);
const WK_R: f32 = 24.0;
const WK_E: i32 = 4;
/// Jak daleko wierzchołek wirnika sięga za krzywą obudowy [komórki].
/// Wirnik jest bryłą bez kolizji, więc wchodzi w komórki ściany; dzięki
/// temu zakrywa całe komórki gazu przy ściance i uszczelnia komory (z luzem
/// potrzebnym przy kontakcie szczelina ~1 komórki przepuszczała prawie całe
/// sprężanie).
const WK_APEX_REACH: f32 = 0.8;
/// Wnęka spalania w środku każdego boku wirnika: półszerokość [stopnie
/// wokół środka wirnika] i głębokość [komórki] — ustala stopień sprężania.
const WK_RECESS_DEG: f32 = 14.0;
const WK_RECESS_DEPTH: f32 = 1.5;
/// Ścięcie boków wirnika [komórki]: pełne poza ±(KEEP + BLEND) stopni od
/// wierzchołka, narasta płynnie od ±KEEP (bez stopnia na brzegu — ostre
/// "ramię" przesuwające się wzdłuż ściany szarpało gaz).
const WK_FLANK_CUT: f32 = 2.0;
const WK_APEX_KEEP_DEG: f32 = 3.0;
const WK_APEX_BLEND_DEG: f32 = 15.0;
/// Promień czopu mimośrodu (bryła wału) [komórki].
const WK_JOURNAL_R: i32 = 6;
/// Regulator: wtrysk tylko poniżej tych obrotów wału (suwak TARGET RPM
/// zmienia go do 600). Wirnik jest bryłą bez kolizji, więc krok gazu dzieli
/// się według pełnej prędkości jego brzegu (do 32 podkroków) — szybciej
/// kręcący się Wankel kosztuje proporcjonalnie więcej czasu na tick.
const WK_MAX_RPM: f32 = 300.0;
/// Wtrysk dawkowany do kanału dolotowego (komora ≈ cylinder Otto, zapłon
/// co obrót wału — jak dwa cylindry czterosuwowe).
const WK_NOZZLE_MM2: f32 = 16.0;
const WK_DOSE_G: f32 = 6.0;

/// Obudowa: epitrochoida P(α) = (R cos α + e cos 3α, R sin α + e sin 3α) w
/// układzie projektowym, obrócona o 90° (oś długa pionowo): świat =
/// O + (−p.y, p.x).
struct Epitrochoid {
    pts: Vec<(f32, f32)>,
    /// Normalne zewnętrzne w punktach.
    nrm: Vec<(f32, f32)>,
    /// Kąt biegunowy punktów (rosnący — krzywa gwiaździsta względem O).
    polar: Vec<f32>,
}

impl Epitrochoid {
    const N: usize = 2880;

    fn new() -> Self {
        let (r, e) = (WK_R, WK_E as f32);
        let mut pts = Vec::with_capacity(Self::N);
        let mut nrm = Vec::with_capacity(Self::N);
        let mut polar = Vec::with_capacity(Self::N);
        for i in 0..Self::N {
            let a = i as f32 / Self::N as f32 * std::f32::consts::TAU;
            let p = (r * a.cos() + e * (3.0 * a).cos(), r * a.sin() + e * (3.0 * a).sin());
            let t = (-r * a.sin() - 3.0 * e * (3.0 * a).sin(), r * a.cos() + 3.0 * e * (3.0 * a).cos());
            let l = (t.0 * t.0 + t.1 * t.1).sqrt();
            pts.push(p);
            nrm.push((t.1 / l, -t.0 / l));
            polar.push(p.1.atan2(p.0).rem_euclid(std::f32::consts::TAU));
        }
        Self { pts, nrm, polar }
    }

    fn to_design(wx: f32, wy: f32) -> (f32, f32) {
        (wy - WK_O.1 as f32, -(wx - WK_O.0 as f32))
    }

    fn to_world(p: (f32, f32)) -> (f32, f32) {
        (WK_O.0 as f32 - p.1, WK_O.1 as f32 + p.0)
    }

    /// Indeks punktu krzywej o kącie biegunowym najbliższym `psi`.
    fn index_at_polar(&self, psi: f32) -> usize {
        let psi = psi.rem_euclid(std::f32::consts::TAU);
        // polar zaczyna się od 0 i rośnie monotonicznie do 2π.
        self.polar.partition_point(|&q| q < psi) % Self::N
    }

    /// Odległość ze znakiem [komórki] punktu świata od krzywej (ujemna w
    /// środku). Daleko od krzywej — przybliżenie promieniowe (wystarcza do
    /// progów rzędu komórki).
    fn sd(&self, wx: f32, wy: f32) -> f32 {
        let p = Self::to_design(wx, wy);
        let k = self.index_at_polar(p.1.atan2(p.0));
        let q = self.pts[k];
        let radial = (p.0 * p.0 + p.1 * p.1).sqrt() - (q.0 * q.0 + q.1 * q.1).sqrt();
        if radial.abs() > 4.0 {
            return radial;
        }
        let mut best = (f32::MAX, 0usize);
        for d in 0..241 {
            let i = (k + Self::N + d - 120) % Self::N;
            let (dx, dy) = (p.0 - self.pts[i].0, p.1 - self.pts[i].1);
            let d2 = dx * dx + dy * dy;
            if d2 < best.0 {
                best = (d2, i);
            }
        }
        let n = self.nrm[best.1];
        let (dx, dy) = (p.0 - self.pts[best.1].0, p.1 - self.pts[best.1].1);
        best.0.sqrt().copysign(dx * n.0 + dy * n.1)
    }
}

/// Komórki obudowy: ściany o środku 0..5 komórek poza krzywą.
fn wankel_housing(g: &mut Grid, ep: &Epitrochoid) {
    let reach = WK_R as i32 + WK_E + 7;
    for wy in WK_O.1 - reach..=WK_O.1 + reach {
        for wx in WK_O.0 - reach..=WK_O.0 + reach {
            let d = ep.sd(wx as f32, wy as f32);
            if d > 0.0 && d <= 5.0 {
                g.set_material(wx as usize, wy as usize, Material::SteelPipe);
            }
        }
    }
}

/// Komórki wirnika (względem jego środka, kąt bryły 0): wszystkie, które
/// przy każdym położeniu wału zostają ≤ WK_APEX_REACH za krzywą obudowy,
/// z ściętymi bokami i wnęką spalania w środku każdego boku.
fn wankel_rotor_cells(ep: &Epitrochoid) -> Vec<(i32, i32)> {
    let e = WK_E as f32;
    let n = WK_R as i32 + 1;
    let steps = 720;
    let poses: Vec<(f32, f32, f32, f32)> = (0..steps)
        .map(|k| {
            let phi = k as f32 / steps as f32 * std::f32::consts::TAU;
            // Wał obraca się 3× szybciej niż wirnik; mimośród przy kącie 0
            // skierowany w dół (+y).
            let th = 3.0 * phi;
            let c = (WK_O.0 as f32 - e * th.sin(), WK_O.1 as f32 + e * th.cos());
            (c.0, c.1, phi.sin(), phi.cos())
        })
        .collect();
    let mut allowed = std::collections::HashSet::new();
    for dy in -n..=n {
        for dx in -n..=n {
            let r2 = dx * dx + dy * dy;
            if r2 as f32 > WK_R * WK_R {
                continue;
            }
            let (x, y) = (dx as f32, dy as f32);
            if poses.iter().all(|&(cx, cy, s, c)| ep.sd(cx + x * c - y * s, cy + x * s + y * c) <= WK_APEX_REACH) {
                allowed.insert((dx, dy));
            }
        }
    }
    // Boki wirnika ścięte o WK_FLANK_CUT poza wierzchołkami (wierzchołki
    // zostają pełne — to one uszczelniają komory), w środku boku wnęka
    // spalania. Przy kącie 0 wierzchołki w kierunkach 90°, 210°, 330°, środki
    // boków 30°, 150°, 270° (y w dół).
    let ang_dist = |a: f32, b: f32| ((a - b + 540.0).rem_euclid(360.0) - 180.0).abs();
    let near_boundary = |dx: i32, dy: i32, depth: f32| {
        let reach = depth.ceil() as i32 + 1;
        (-reach..=reach).any(|oy| (-reach..=reach).any(|ox| ((ox * ox + oy * oy) as f32) <= depth * depth && !allowed.contains(&(dx + ox, dy + oy))))
    };
    let mut cells: Vec<(i32, i32)> = allowed
        .iter()
        .copied()
        .filter(|&(dx, dy)| {
            let a = (dy as f32).atan2(dx as f32).to_degrees();
            let apex = [90.0f32, 210.0, 330.0].iter().map(|&v| ang_dist(a, v)).fold(f32::MAX, f32::min);
            let flank = [30.0f32, 150.0, 270.0].iter().map(|&v| ang_dist(a, v)).fold(f32::MAX, f32::min);
            // Ścięcie narasta płynnie od wierzchołka (bez stopnia na brzegu).
            let blend = ((apex - WK_APEX_KEEP_DEG) / WK_APEX_BLEND_DEG).clamp(0.0, 1.0);
            let mut depth = WK_FLANK_CUT * blend * blend * (3.0 - 2.0 * blend);
            if flank <= WK_RECESS_DEG {
                depth += WK_RECESS_DEPTH;
            }
            depth <= 0.0 || !near_boundary(dx, dy, depth)
        })
        .collect();
    cells.sort_unstable();
    cells
}

/// Silnik Wankla (rotacyjny): trójkątny wirnik w obudowie
/// epitrochoidalnej, czop mimośrodu (bryła wału na łożysku w O), wirnik na
/// czopie (przegub) i przekładnia 1:3 (wirnik obraca się 3× wolniej niż
/// wał — zamiast nieruchomego koła zębatego obudowy i uzębienia wirnika),
/// łańcuch 1:1 do koła zamachowego pod obudową. Okna dolotowe i wylotowe w
/// obwodzie obudowy (po lewej) otwiera i zamyka sam wirnik — bez zaworów;
/// dwie świece (leading/trailing) po prawej. Każda z trzech komór przechodzi
/// pełny cykl Otto na obrót wirnika, więc zapłon raz na obrót wału.
pub fn engine_wankel() -> EngineScene {
    let mut g = engine_world();
    let steel = Material::SteelPipe;
    let ep = Epitrochoid::new();
    wankel_housing(&mut g, &ep);
    let (ox, oy) = WK_O;
    let c = (ox, oy + WK_E);

    // Okna i kanały: dolot w górę-lewo (α = 135° w układzie projektowym),
    // wylot w dół-lewo (α = 45°), 5 wierszy wysokości, w lewo do x = 8.
    let port_y = |alpha_deg: f32| {
        let a = alpha_deg.to_radians();
        let p = (WK_R * a.cos() + WK_E as f32 * (3.0 * a).cos(), WK_R * a.sin() + WK_E as f32 * (3.0 * a).sin());
        Epitrochoid::to_world(p).1.round() as usize
    };
    let intake_y = port_y(135.0);
    let exhaust_y = port_y(45.0);
    for py in [intake_y, exhaust_y] {
        for x in 8..ox as usize {
            for y in py - 2..=py + 2 {
                if ep.sd(x as f32, y as f32) > 0.0 {
                    g.set_material(x, y, Material::Empty);
                }
            }
            for y in [py - 3, py + 3] {
                if ep.sd(x as f32, y as f32) > 5.0 {
                    g.set_material(x, y, steel);
                }
            }
        }
    }
    // Świece (leading/trailing): pierwsza komórka ściany na prawo od komory
    // w wierszach O.y ± 3, przy przewężce, gdzie jest komora w GMP sprężania.
    let mut plugs = Vec::new();
    for y in [oy - 3, oy + 3] {
        let x = (ox..ox + WK_R as i32).find(|&x| g.material_at(x as usize, y as usize) == steel).expect("ściana obudowy");
        g.set_material(x as usize, y as usize, Material::SparkPlug);
        plugs.push((x as usize, y as usize));
    }
    // Wtryskiwacz w górnej ściance kanału dolotowego blisko okna (krótka
    // droga paliwa — regulator szybciej odcina), zbiornik nad nim.
    let injector = (84usize, intake_y - 3);
    g.set_material(injector.0, injector.1, Material::Injector);
    fuel_tank_and_line(&mut g, injector.0, injector.1 - 1, Material::Gasoline);

    // Wirnik (żeliwny, jak w Mazdzie) i czop mimośrodu.
    let rotor_cells: Vec<RotatingBodyCellSpec> = wankel_rotor_cells(&ep)
        .into_iter()
        .map(|(dx, dy)| RotatingBodyCellSpec { dx: c.0 + dx, dy: c.1 + dy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 })
        .collect();
    let rotor = g.spawn_rotating_body(0.0, 0.0, rotor_cells).expect("wirnik");
    // Bez kolizji: wierzchołki wchodzą w ścianę (uszczelnienie), a czop
    // mimośrodu leży na wirniku (bez otworu — pierścień gazu między dwiema
    // bryłami obracającymi się z różną prędkością dawał skoki ciśnienia).
    g.set_body_collides(rotor, false);
    let mut shaft_cells = Vec::new();
    for dy in -WK_JOURNAL_R..=WK_JOURNAL_R {
        for dx in -WK_JOURNAL_R..=WK_JOURNAL_R {
            if dx * dx + dy * dy <= WK_JOURNAL_R * WK_JOURNAL_R {
                shaft_cells.push(RotatingBodyCellSpec { dx: c.0 + dx, dy: c.1 + dy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
            }
        }
    }
    let shaft = g.spawn_rotating_body(0.0, 0.0, shaft_cells).expect("wał mimośrodowy");
    g.add_revolute_joint(None, shaft, (ox as f32, oy as f32), None, 20.0).expect("łożysko wału");
    g.add_revolute_joint(Some(shaft), rotor, (c.0 as f32, c.1 as f32), None, 0.0).expect("łożysko wirnika");
    g.add_gear_joint(shaft, rotor, 1.0 / 3.0).expect("przekładnia wirnika");

    // Koło zamachowe pod obudową na łańcuchu 1:1.
    let (fx, fy) = (ox as f32, 206.0f32);
    let mut fly_cells = Vec::new();
    for wy in (fy as i32 - 15)..=(fy as i32 + 15) {
        for wx in (fx as i32 - 15)..=(fx as i32 + 15) {
            let (ddx, ddy) = (wx as f32 - fx, wy as f32 - fy);
            if ddx * ddx + ddy * ddy <= 14.0 * 14.0 {
                fly_cells.push(RotatingBodyCellSpec { dx: wx, dy: wy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
            }
        }
    }
    let flywheel = g.spawn_rotating_body(0.0, 0.0, fly_cells).expect("koło zamachowe");
    let crank_joint = g.add_revolute_joint(None, flywheel, (fx, fy), None, CRANK_LOAD_NM).expect("łożysko koła");
    g.add_gear_joint(shaft, flywheel, 1.0).expect("łańcuch");

    let starter_rule = add_starter(&mut g, flywheel, crank_joint, 40_000.0);
    // ECU: GMP sprężania przy kącie wału 270° (mimośród i środek boku
    // wirnika skierowane w prawo, na świece) — co obrót wału inna komora.
    // Wtrysk w połowie obrotu przed GMP, iskra 5..30° przed GMP.
    let angle = Sensor::BodyAngle { body: flywheel, period_deg: 360.0 };
    let governor = Some(Gate { sensor: Sensor::BodyRpm { body: flywheel }, threshold: WK_MAX_RPM, mode: ThresholdMode::ActivateBelow });
    g.add_automation_rule(rule(
        angle,
        ThresholdMode::Window { from: 100.0, to: 280.0 },
        0.0,
        Actuator::Injector { x: injector.0, y: injector.1, nozzle_area_mm2: WK_NOZZLE_MM2, rail_pressure_bar: 3.0, dose_g: WK_DOSE_G },
        governor,
    ));
    for &(x, y) in &plugs {
        g.add_automation_rule(rule(angle, ThresholdMode::Window { from: 240.0, to: 265.0 }, 0.0, Actuator::Spark { x, y }, None));
    }
    EngineScene { grid: g, flywheel, piston: rotor, crank_joint, starter_rule, camera: (0, 100) }
}
