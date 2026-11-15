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
    /// Maszyna parowa: kanał dolotowy zasilany z kotła (bez paliwa i iskry),
    /// cykl 360° z odcięciem dolotu.
    Steam,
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
        Ignition::Steam => 3,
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
    for (k, (x0, x1)) in [intake_x, exhaust_x].into_iter().enumerate() {
        // Parowa: kanał dolotowy prowadzi wyżej, do rury z kotła (zamknięty u góry).
        let top = if ignition == Ignition::Steam && k == 0 { STEAM_DUCT_TOP } else { duct_top };
        rect(g, x0 - 1, top, x0 - 1, head_top - 1, steel);
        rect(g, x1 + 1, top, x1 + 1, head_top - 1, steel);
        if ignition == Ignition::Steam && k == 0 {
            rect(g, x0 - 1, top, x1 + 1, top, steel);
        }
    }
    if matches!(ignition, Ignition::Steam | Ignition::Pump) {
        return build_cylinder_mechanics(g, dx, cx, bx0, crank_deg, cycle_deg, ignition, intake_x, exhaust_x, head_bottom, tdc_pin_y);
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
                Actuator::Injector { x: injector.0, y: injector.1, nozzle_area_mm2: 4.0, rail_pressure_bar: 3.0 },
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

    CylinderParts { flywheel, piston, crank_joint }
}

/// Wysokość, do której sięga kanał dolotowy maszyny parowej (rura z kotła).
pub const STEAM_DUCT_TOP: usize = 56;

/// Tarcza korby z czopem, tłok, prowadnica i korbowód cylindra.
fn cylinder_bodies(g: &mut Grid, cx: f32, bx0: usize, crank_deg: f32, _tdc_pin_y: f32) -> CylinderParts {
    // Koło zamachowe z czopem korby: tarcza R = 14 komórek.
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

/// Cylinder bez paliwa: maszyna parowa albo sprężarka (cykl 360°).
#[allow(clippy::too_many_arguments)]
fn build_cylinder_mechanics(
    g: &mut Grid,
    _dx: isize,
    cx: f32,
    bx0: usize,
    crank_deg: f32,
    cycle_deg: f32,
    ignition: Ignition,
    intake_x: (usize, usize),
    exhaust_x: (usize, usize),
    head_bottom: usize,
    tdc_pin_y: f32,
) -> CylinderParts {
    let parts = cylinder_bodies(g, cx, bx0, crank_deg, tdc_pin_y);
    if ignition == Ignition::Pump {
        // Sprężarka: samoczynne zawory zwrotne zamiast rozrządu — ssący
        // przepuszcza w dół (do cylindra), tłoczny w górę (do zbiornika).
        // Otwierają się same od różnicy ciśnień, jak zaworki płytkowe.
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
        return parts;
    }
    let angle = Sensor::BodyAngle { body: parts.flywheel, period_deg: 360.0 };
    let win = |from: f32, to: f32| ThresholdMode::Window { from: (from + cycle_deg).rem_euclid(360.0), to: (to + cycle_deg).rem_euclid(360.0) };
    // Para: dolot od GMP przez 70° (odcięcie — dalej rozprężanie), wylot
    // w suwie powrotnym.
    let (intake_win, exhaust_win) = (win(2.0, 70.0), win(180.0, 350.0));
    g.add_automation_rule(rule(angle, intake_win, 0.0, Actuator::Valve { x: intake_x.0, y: head_bottom }, None));
    g.add_automation_rule(rule(angle, exhaust_win, 0.0, Actuator::Valve { x: exhaust_x.0, y: head_bottom }, None));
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
    let g = &mut sc.grid;
    let steel = Material::SteelPipe;
    let fly = sc.flywheel;
    // Cylinder poziomy (w lewo od wału): tuleja w rzędach 190..209.
    let (y0, y1) = (190usize, 209usize);
    let (head_x0, head_x1) = (61usize, 64usize);
    let open_end = 101usize;
    rect(g, head_x0, y0 - 3, open_end, y0 - 1, steel);
    rect(g, head_x0, y1 + 1, open_end, y1 + 3, steel);
    rect(g, head_x0, y0 - 3, head_x1, y1 + 3, steel);
    let intake = (192usize, 195usize);
    let exhaust = (204usize, 207usize);
    rect(g, head_x0, intake.0, head_x1, intake.1, Material::Valve);
    rect(g, head_x0, exhaust.0, head_x1, exhaust.1, Material::Valve);
    for (r0, r1) in [intake, exhaust] {
        rect(g, 30, r0 - 1, head_x0 - 1, r0 - 1, steel);
        rect(g, 30, r1 + 1, head_x0 - 1, r1 + 1, steel);
    }
    let plug = (head_x1, 200usize);
    g.set_material(plug.0, plug.1, Material::SparkPlug);
    // Wtryskiwacz w górnej ściance kanału dolotowego, zasilanie z góry.
    let injector = (45usize, intake.0 - 1);
    g.set_material(injector.0, injector.1, Material::Injector);
    fuel_tank_and_line(g, injector.0, injector.1 - 1, Material::Gasoline);
    // Tłok poziomy na wspólnym czopie korby (przy kącie 0 czop jest u góry).
    let pin = (CX, CY - CRANK_R);
    let pin_y = (y0 + y1) as f32 / 2.0;
    let px = CX - (ROD_L * ROD_L - (pin.1 - pin_y).powi(2)).sqrt();
    let mut cells = Vec::new();
    for dxp in 0..4 {
        for dyp in 0..(y1 - y0 + 1) as i32 {
            cells.push(RotatingBodyCellSpec { dx: dxp, dy: dyp, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
        }
    }
    let piston = g.spawn_rotating_body(px - 1.5, y0 as f32, cells).expect("tłok poziomy");
    g.add_prismatic_joint(None, piston, (px, pin_y), (1.0, 0.0), None, 300.0).expect("prowadnica");
    g.add_distance_joint(Some(fly), pin, piston, (px, pin_y)).expect("korbowód");
    // Rozrząd cylindra poziomego: GMP przy kącie wału 270° (czop w lewo).
    let angle = Sensor::BodyAngle { body: fly, period_deg: 720.0 };
    let governor = Some(Gate { sensor: Sensor::BodyRpm { body: fly }, threshold: MAX_RPM, mode: ThresholdMode::ActivateBelow });
    let phase = 270.0;
    g.add_automation_rule(rule(angle, shifted(700.0, 200.0, phase), 0.0, Actuator::Valve { x: head_x0, y: intake.0 }, None));
    g.add_automation_rule(rule(angle, shifted(500.0, 20.0, phase), 0.0, Actuator::Valve { x: head_x0, y: exhaust.0 }, None));
    g.add_automation_rule(rule(
        angle,
        shifted(10.0, 160.0, phase),
        0.0,
        Actuator::Injector { x: injector.0, y: injector.1, nozzle_area_mm2: 4.0, rail_pressure_bar: 3.0 },
        governor,
    ));
    g.add_automation_rule(rule(angle, shifted(330.0, 355.0, phase), 0.0, Actuator::Spark { x: plug.0, y: plug.1 }, None));
    // Dwa cylindry: większe obciążenie wału.
    g.set_joint_friction(sc.crank_joint, 2.0 * CRANK_LOAD_NM);
    sc.camera = (0, 120);
    sc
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

/// Turbina parowa: kocioł (woda + para, do 3 bar) z grzałkami przy lustrze
/// sterowanymi presostatem, zawór otwierany po rozgrzaniu (reguła czasu),
/// szeroki kanał kierujący strumień pary na dolne łopatki lekkiego wirnika;
/// pasek 1:2 na koło robocze. Wąska dysza nie nadaje się w tej skali: strumień
/// szerokości 1–2 komórek rozmywa się po kilku komórkach.
pub fn turbine_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (240usize, 180usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    // Kocioł x 10..80, y 30..140; woda w wierszach 100..139.
    let (bx0, bx1, by0, by1) = (10usize, 80usize, 30usize, 140usize);
    rect(&mut g, bx0, by0, bx1, by0, steel);
    rect(&mut g, bx0, by1, bx1, by1, steel);
    rect(&mut g, bx0, by0, bx0, by1, steel);
    rect(&mut g, bx1, by0, bx1, by1, steel);
    rect(&mut g, bx0 + 1, 100, bx1 - 1, by1 - 1, Material::Water);
    let (t_sat, p0) = (407.0f32, 3.0e5f64);
    let steam = crate::simulation::species::pure_state(crate::simulation::species::Species::H2O, p0, t_sat as f64);
    for y in by0..=by1 {
        for x in bx0..=bx1 {
            match g.material_at(x, y) {
                Material::Water | Material::SteelPipe => g.set_temperature(x, y, t_sat),
                m if crate::materials::properties(m).is_gas => g.set_gas_state(x, y, steam, t_sat),
                _ => {}
            }
        }
    }
    // Palenisko: grzałki na lustrze wody, dopóki ciśnienie < 3 bar.
    for hx in (bx0 + 2..bx1 - 1).step_by(2) {
        g.add_automation_rule(rule(
            Sensor::Pressure { x: 45, y: 60 },
            ThresholdMode::ActivateBelow,
            3.0e5,
            Actuator::Heater { x: hx, y: 100, radius: 1, power_watts: 300_000.0 },
            None,
        ));
    }
    // Zawór w prawej ściance (y 60..67) i kanał do wirnika.
    let (ny0, ny1) = (60usize, 67usize);
    for y in ny0..=ny1 {
        g.set_material(bx1, y, Material::Valve);
    }
    rect(&mut g, bx1, ny0 - 1, 150, ny0 - 1, steel);
    rect(&mut g, bx1, ny1 + 1, 150, ny1 + 1, steel);
    g.add_automation_rule(rule(Sensor::Time, ThresholdMode::ActivateAbove, 1.0, Actuator::Valve { x: bx1, y: ny0 }, None));
    // Wirnik (drewno): piasta R=3, 8 łopatek 2×18; strumień w y 60..67
    // trafia w dolne łopatki (10..17 komórek pod osią).
    let (rcx, rcy) = (176.0f32, 50.0f32);
    let mut cells: Vec<RotatingBodyCellSpec> = Vec::new();
    let mut add = |x: i32, y: i32| {
        if !cells.iter().any(|c| c.dx == x && c.dy == y) {
            cells.push(RotatingBodyCellSpec { dx: x, dy: y, material: Material::Wood, temperature: 293.15, fuel_fraction: 0.0 });
        }
    };
    for dy in -3..=3 {
        for dx in -3..=3 {
            if dx * dx + dy * dy <= 9 {
                add(rcx as i32 + dx, rcy as i32 + dy);
            }
        }
    }
    for k in 0..8 {
        let a = k as f32 * std::f32::consts::TAU / 8.0;
        let (ux, uy) = (a.cos(), a.sin());
        let mut r = 3.0;
        while r <= 18.0 {
            for t in [-0.5f32, 0.5] {
                add((rcx + ux * r - uy * t).round() as i32, (rcy + uy * r + ux * t).round() as i32);
            }
            r += 0.5;
        }
    }
    let rotor = g.spawn_rotating_body(0.0, 0.0, cells).expect("wirnik");
    let (ox, oy, _, _) = g.body_kinematics(rotor).unwrap();
    g.add_revolute_joint(None, rotor, (ox, oy), None, 0.3).expect("oś wirnika");
    // Osłona górnej połowy wirnika (półpierścień R 20,5..22): para odbita
    // od łopatek nie hamuje łopatek wracających górą.
    for y in 25..52usize {
        for x in 150..202usize {
            let (dx, dy) = (x as f32 - rcx, y as f32 - rcy);
            let r = (dx * dx + dy * dy).sqrt();
            if (20.5..22.0).contains(&r) && dy <= 2.0 {
                g.set_material(x, y, steel);
            }
        }
    }
    // Koło robocze za paskiem 1:2.
    let pulley = gear_body(&mut g, 220, 50, 6, Material::Aluminium);
    g.add_revolute_joint(None, pulley, (220.0, 50.0), None, 0.5).expect("oś");
    g.add_gear_joint(rotor, pulley, 0.5).expect("pasek");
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

/// Maszyna parowa: kocioł (woda + para 3 bar) z grzałką sterowaną
/// presostatem, rura parowa do kanału dolotowego, cylinder jednostronnego
/// działania z odcięciem dolotu, wylot do atmosfery.
pub fn steam_engine() -> EngineScene {
    let mut g = engine_world();
    let steel = Material::SteelPipe;
    // Wał ustawiony 20° za GMP (para od razu daje moment — bez martwego
    // punktu przy starcie); rozrząd przesunięty o −20°.
    let cyl = build_cylinder(&mut g, 0, 20.0, -20.0, Ignition::Steam);
    let mut rules: Vec<AutomationRule> = g.automation_rules().to_vec();
    while !g.automation_rules().is_empty() {
        g.remove_automation_rule(0);
    }
    // Rozruch: pchnięcie tylko, gdy wał prawie stoi (pierwsze 3 s) — nie
    // ogranicza obrotów, gdy para już napędza.
    g.add_automation_rule(rule(
        Sensor::BodyRpm { body: cyl.flywheel },
        ThresholdMode::ActivateBelow,
        10.0,
        Actuator::JointMotor { joint: cyl.crank_joint, speed_rad_s: 3.0, max_torque: 20_000.0 },
        Some(Gate { sensor: Sensor::Time, threshold: 3.0, mode: ThresholdMode::ActivateBelow }),
    ));
    for r in rules.drain(..) {
        g.add_automation_rule(r);
    }
    // Obciążenie wału (maszyna parowa pracuje wolno — zużycie pary w granicach
    // wydajności kotła).
    g.set_joint_friction(cyl.crank_joint, 1000.0);
    // Prowadnica tłoka (kolejny więz po łożysku wału): lżejsze pierścienie.
    g.set_joint_friction(cyl.crank_joint + 1, 100.0);
    // Kocioł x 60..100, y 40..96: woda w rzędach 70..95, nad nią para.
    let (bx0, bx1, by0, by1) = (60usize, 100usize, 40usize, 96usize);
    rect(&mut g, bx0, by0, bx1, by0, steel);
    rect(&mut g, bx0, by1, bx1, by1, steel);
    rect(&mut g, bx0, by0, bx0, by1, steel);
    rect(&mut g, bx1, by0, bx1, by1, steel);
    let (t_sat, p0) = (425.0f32, 5.0e5f64);
    rect(&mut g, bx0 + 1, 70, bx1 - 1, by1 - 1, Material::Water);
    // Rura parowa: z górnej części kotła w prawo do kanału dolotowego (x 112..117).
    let duct_left_wall = BORE_X0 + 1;
    rect(&mut g, bx1, 57, duct_left_wall, 57, steel);
    rect(&mut g, bx1, 62, duct_left_wall, 62, steel);
    for y in 58..=61 {
        g.set_material(bx1, y, Material::Empty);
        g.set_material(duct_left_wall, y, Material::Empty);
    }
    // Stan początkowy: woda i para w nasyceniu przy 3 bar, gorące ścianki.
    let steam = crate::simulation::species::pure_state(crate::simulation::species::Species::H2O, p0, t_sat as f64);
    for y in by0..=by1 {
        for x in bx0..=duct_left_wall + 5 {
            match g.material_at(x, y) {
                Material::Water | Material::SteelPipe => g.set_temperature(x, y, t_sat),
                m if crate::materials::properties(m).is_gas => {
                    let in_boiler = x > bx0 && x < bx1 && y > by0 && y < 70;
                    let in_pipe = (bx1..duct_left_wall).contains(&x) && (58..=61).contains(&y);
                    let in_duct = (duct_left_wall..=duct_left_wall + 4).contains(&x) && y > STEAM_DUCT_TOP;
                    if in_boiler || in_pipe || in_duct {
                        g.set_gas_state(x, y, steam, t_sat);
                    }
                }
                _ => {}
            }
        }
    }
    // Ścianki cylindra i głowicy też ciepłe (mniej skraplania na starcie).
    for y in 130..182 {
        for x in BORE_X0 - 3..BORE_X0 + BORE_W + 3 {
            if g.material_at(x, y) == Material::SteelPipe {
                g.set_temperature(x, y, 390.0);
            }
        }
    }
    // Presostat: palenisko grzeje warstwę przy lustrze wody (para powstaje
    // tylko na granicy woda–gaz; ciepło w głębi płynęłoby do niej powoli),
    // dopóki ciśnienie < 5 bar. Rząd małych grzałek dokładnie na lustrze.
    for hx in (bx0 + 2..bx1 - 1).step_by(3) {
        g.add_automation_rule(rule(
            Sensor::Pressure { x: 80, y: 50 },
            ThresholdMode::ActivateBelow,
            5.0e5,
            Actuator::Heater { x: hx, y: 70, radius: 1, power_watts: 40_000.0 },
            None,
        ));
    }
    EngineScene { grid: g, flywheel: cyl.flywheel, piston: cyl.piston, crank_joint: cyl.crank_joint, starter_rule: 0, camera: (0, 30) }
}

/// Maszyna parowa dwustronnego działania: cylinder zamknięty od dołu
/// (korbowód to przegub bez geometrii, więc dno jest szczelne), para
/// pracuje na przemian nad i pod tłokiem. Druga rura z przestrzeni pary
/// kotła prowadzi do zaworu dolotowego przy dnie; wylot dolnej komory w
/// prawej ściance. Rozrząd dolnej komory przesunięty o 180°. Palenisko
/// dwa razy mocniejsze (para na dwa suwy pracy na obrót).
pub fn steam_engine_double_acting() -> EngineScene {
    let mut sc = steam_engine();
    let g = &mut sc.grid;
    let steel = Material::SteelPipe;
    let (bx0, bx1) = (BORE_X0, BORE_X0 + BORE_W - 1); // wnętrze 111..130
    // Dno cylindra (pod tłokiem w DMP zostają wiersze 178..179).
    rect(g, bx0, 180, bx1, 181, steel);
    // Rura z kotła: wylot z przestrzeni pary (prawa ścianka kotła, y 64..67),
    // pion x 101..104 do y 179, poziomo (y 178..179) do zaworu w lewej
    // ściance cylindra (x 108..110).
    rect(g, 100, 63, 105, 63, steel);
    rect(g, 105, 63, 105, 177, steel);
    rect(g, 100, 97, 100, 181, steel);
    rect(g, 100, 181, 107, 181, steel);
    rect(g, 105, 177, 107, 177, steel);
    rect(g, 105, 180, 107, 180, steel);
    for y in 64..=67 {
        g.set_material(100, y, Material::Empty);
    }
    for y in 178..=179 {
        for x in bx0 - 3..bx0 {
            g.set_material(x, y, Material::Valve);
        }
        for x in bx1 + 1..=bx1 + 3 {
            g.set_material(x, y, Material::Valve);
        }
    }
    // Wylot dolnej komory: kanał y 178..179 w prawo do x = 150 (atmosfera).
    rect(g, bx1 + 4, 177, 150, 177, steel);
    rect(g, bx1 + 4, 180, 150, 180, steel);
    // Para w nowej rurze (jak w kotle).
    let (t_sat, p0) = (425.0f32, 5.0e5f64);
    let steam = crate::simulation::species::pure_state(crate::simulation::species::Species::H2O, p0, t_sat as f64);
    for y in 64..=179 {
        for x in 101..=107 {
            if crate::materials::properties(g.material_at(x, y)).is_gas && (x <= 104 || y >= 178) {
                g.set_gas_state(x, y, steam, t_sat);
            }
        }
    }
    // Rozrząd dolnej komory: górny dolot 342..50°, wylot 160..330° (z
    // przesunięciem rozrządu maszyny parowej o −20°) — dół o 180° później.
    let angle = Sensor::BodyAngle { body: sc.flywheel, period_deg: 360.0 };
    g.add_automation_rule(rule(angle, ThresholdMode::Window { from: 162.0, to: 230.0 }, 0.0, Actuator::Valve { x: bx0 - 2, y: 178 }, None));
    g.add_automation_rule(rule(angle, ThresholdMode::Window { from: 340.0, to: 150.0 }, 0.0, Actuator::Valve { x: bx1 + 2, y: 178 }, None));
    // Dwa razy więcej pary na obrót: drugi rząd grzałek na lustrze (między
    // grzałkami maszyny jednostronnej), ten sam presostat 5 bar.
    for hx in (61 + 2..100 - 1).step_by(3) {
        g.add_automation_rule(rule(
            Sensor::Pressure { x: 80, y: 50 },
            ThresholdMode::ActivateBelow,
            5.0e5,
            Actuator::Heater { x: hx + 1, y: 70, radius: 1, power_watts: 40_000.0 },
            None,
        ));
    }
    sc
}

/// Maszyna parowa z płaskim regulatorem odśrodkowym (odpowiednik
/// regulatora Watta w 2D): tarcza napędzana paskiem 1:2 od wału, na niej dwa
/// ciężarki na promieniowych prowadnicach ściągane sprężynami. Im szybciej,
/// tym dalej rozchodzą się ciężarki; czujnik wysuwu prowadnicy (JOINT LEN)
/// zamyka dolot pary, gdy wysuw przekroczy próg.
pub fn steam_engine_governor() -> EngineScene {
    let mut sc = steam_engine();
    let g = &mut sc.grid;
    let (gx, gy) = (190.0f32, 200.0f32);
    let disk = gear_body(g, gx as i32, gy as i32, 5, Material::Iron);
    g.add_revolute_joint(None, disk, (gx, gy), None, 5.0).expect("oś regulatora");
    g.add_gear_joint(sc.flywheel, disk, 2.0).expect("pasek regulatora");
    // Ciężarki 3×3 (żelazo) w odległości 9 komórek od osi; prowadnice
    // promieniowe względem tarczy (obracają się z nią), wysuw 0..10 komórek.
    let mut slide = 0;
    for side in [1.0f32, -1.0] {
        let wx = gx + side * 9.0;
        let wb = block_body(g, wx as i32 - 1, gy as i32 - 1, 3, 3, Material::Iron);
        let (bx, by, _, _) = g.body_kinematics(wb).unwrap();
        let j = g.add_prismatic_joint(Some(disk), wb, (bx, by), (side, 0.0), Some((0.0, 0.5)), 2.0).expect("prowadnica ciężarka");
        g.add_spring_joint(Some(disk), (gx, gy), wb, (bx, by), 12_000.0, 40.0).expect("sprężyna");
        if side > 0.0 {
            slide = j;
        }
    }
    // Dolot pary tylko, gdy ciężarki nie odeszły dalej niż próg.
    let rules: Vec<AutomationRule> = g.automation_rules().to_vec();
    if let Some(k) = rules.iter().position(|r| matches!(r.actuator, Actuator::Valve { .. }) && matches!(r.sensor, Sensor::BodyAngle { .. })) {
        let mut r = rules[k];
        r.gate = Some(Gate { sensor: Sensor::JointLength { joint: slide }, threshold: GOVERNOR_SLIDE_CELLS, mode: ThresholdMode::ActivateBelow });
        g.remove_automation_rule(k);
        g.add_automation_rule(r);
    }
    sc
}

/// Próg wysuwu ciężarków regulatora [komórki], powyżej którego dolot pary
/// jest zamknięty.
pub const GOVERNOR_SLIDE_CELLS: f32 = 3.0;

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
