//! Reference scenes (step 6, M6): single-cylinder four-stroke engines built only
//! from the same blocks the player has (materials, bodies, constraints,
//! automation rules). They serve as proof that the physics works and as
//! acceptance tests; the player builds their own.
//!
//! Common layout (cell = 5 cm):
//! - vertical cylinder, bore 20 cells (1 m), stroke 24 (1.2 m), connecting rod
//!   36 cells, crankshaft at (120.5, 200),
//! - flywheel with a crank pin (a body on a joint to the world, with bearing
//!   friction), piston (a body on a guide, ring friction), connecting rod (a
//!   distance constraint),
//! - head with intake and exhaust valves, ports to the atmosphere,
//! - fuel system: vented tank → gravity line → unit injector,
//! - "ECU": automation rules on a crank angle sensor with a 720° period
//!   (camshaft), with a speed governor (injection only below the limit, like old
//!   "hit-and-miss" stationary engines) and a starter (shaft joint motor below
//!   40 rpm).

use crate::materials::Material;
use crate::simulation::automation::{Actuator, AutomationRule, Gate, Sensor, ThresholdMode};
use crate::simulation::rotating_body::RotatingBodyCellSpec;
use crate::world::grid::Grid;

/// Width of the engine scenes' world = view width (engine in the middle,
/// x = 120.5); more air around would only cost gas solver time.
pub const WORLD_W: usize = 240;
pub const WORLD_H: usize = 270;

/// Result of building an engine scene: the grid + indices of key elements.
#[allow(dead_code)] // piston/crank_joint/starter_rule: used by the acceptance tests
pub struct EngineScene {
    pub grid: Grid,
    pub flywheel: usize,
    pub piston: usize,
    pub crank_joint: usize,
    /// Index of the starter rule (tests may remove it after start-up).
    pub starter_rule: usize,
    pub camera: (isize, isize),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Ignition {
    /// Gasoline, port injection, spark ignition.
    Spark,
    /// Diesel fuel, direct injection near the end of compression, auto-ignition
    /// (the glow plug heats the chamber only during start-up).
    Compression,
    /// Compressor: intake from the air, outlet into a closed tank, 360° cycle.
    Pump,
}

const CX: f32 = 120.5;
const CY: f32 = 200.0;
const CRANK_R: f32 = 12.0;
const ROD_L: f32 = 36.0;
const BORE_X0: usize = 111; // cylinder interior x = 111..=130
const BORE_W: usize = 20;
/// Speed governor: injection only below this speed.
const MAX_RPM: f32 = 300.0;
/// Shaft load (the engine "drives a brake"): bearing friction torque [N·m].
/// With the load the engine fires in almost every cycle at ~300 rpm.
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

/// Parts of one cylinder (engine module).
pub struct CylinderParts {
    pub flywheel: usize,
    pub piston: usize,
    pub crank_joint: usize,
}

/// Angle window shifted by the cycle phase (wraps at 720°).
fn shifted(from: f32, to: f32, phase: f32) -> ThresholdMode {
    ThresholdMode::Window { from: (from + phase).rem_euclid(720.0), to: (to + phase).rem_euclid(720.0) }
}

/// Cylinder module: liner, head with valves and ports, fuel system, crank disc
/// with pin, piston with connecting rod and timing rules ("ECU"). `dx`:
/// horizontal offset [cells], `crank_deg`: crank pin position relative to TDC
/// at disc angle 0, `cycle_deg`: phase in the 720° cycle (firing order in a
/// multi-cylinder engine).
pub fn build_cylinder(g: &mut Grid, dx: isize, crank_deg: f32, cycle_deg: f32, ignition: Ignition) -> CylinderParts {
    let steel = Material::SteelPipe;
    let ox = |x: usize| (x as isize + dx) as usize;
    let bx0: usize = ox(BORE_X0);
    let cx = CX + dx as f32;

    // Piston at TDC: top edge at y = 150.
    let tdc_pin_y = CY - CRANK_R - ROD_L; // 152
    let piston_top_tdc = tdc_pin_y - 2.0; // 150

    // Head: compression space above the piston at TDC.
    //  Otto: 5 rows (+½) → compression ratio ≈ 5.4.
    //  Diesel: 1 row (+½) → ≈ 17.
    let chamber_rows: usize = match ignition {
        Ignition::Spark => 5,
        Ignition::Compression | Ignition::Pump => 1,
    };
    let head_bottom = piston_top_tdc as usize - chamber_rows - 1; // last row of the head
    let head_top = head_bottom - 3;

    // Cylinder walls (3 cells thick) from the head to the bottom of the liner.
    rect(g, bx0 - 3, head_top, bx0 - 1, 181, steel);
    rect(g, bx0 + BORE_W, head_top, bx0 + BORE_W + 2, 181, steel);
    // Head.
    rect(g, bx0 - 3, head_top, bx0 + BORE_W + 2, head_bottom, steel);

    // Valves (groups through the full head thickness) and ports to the atmosphere.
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

    // Ignition: a spark plug in the head (Otto) or a glow plug + injector in the
    // head (Diesel).
    let plug = (bx0 + 9, head_bottom);
    let mut fuel_tank_material = Material::Gasoline;
    let injector;
    match ignition {
        Ignition::Spark => {
            g.set_material(plug.0, plug.1, Material::SparkPlug);
            // Injection into the intake port (left wall of the port).
            injector = (intake_x.0 - 1, 125usize);
        }
        _ => {
            fuel_tank_material = Material::Diesel;
            // Injector in the head above the chamber, fed from above.
            injector = (bx0 + 10, head_bottom);
        }
    }
    g.set_material(injector.0, injector.1, Material::Injector);

    // Fuel system: tank above the line, a vertical line down to the cell feeding
    // the injector.
    let (supply_x, supply_y) = match ignition {
        Ignition::Spark => (injector.0 - 1, injector.1),
        _ => (injector.0, injector.1 - 1),
    };
    let pipe_top = 81;
    // Line walls (x±1), bottom under the feed cell (Otto).
    for y in pipe_top..=supply_y {
        for x in [supply_x - 1, supply_x + 1] {
            if g.material_at(x, y) == Material::Empty {
                g.set_material(x, y, steel);
            }
        }
    }
    if ignition == Ignition::Spark {
        // Line bottom across the full width (liquid also runs down the slope).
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
                // 4 mm²: roughly stoichiometric mixture in the cylinder (1 mm² gave φ ≈ 0.3,
                // too lean, the flame from the spark died).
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
            // Glow plug during start-up (cold walls take heat from the compressed air).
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

/// Flywheel (disc R = 14 cells) on a bearing to the world at (cx, CY), with
/// bearing friction as the shaft load. Returns (body, joint).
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

/// Crank disc with pin, piston, guide and connecting rod of a cylinder.
fn cylinder_bodies(g: &mut Grid, cx: f32, bx0: usize, crank_deg: f32, _tdc_pin_y: f32) -> CylinderParts {
    let (flywheel, crank_joint) = flywheel_on_bearing(g, cx);

    // Piston 20×4 cells, centre of mass on the gudgeon pin.
    let mut piston_cells = Vec::new();
    for dx in 0..BORE_W as i32 {
        for dy in 0..4 {
            piston_cells.push(RotatingBodyCellSpec { dx, dy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 });
        }
    }
    // Crank pin shifted by `crank_deg`; the piston where the connecting rod puts it.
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

/// Compressor cylinder (no fuel): automatic check valves instead of timing; the
/// suction one passes downwards (into the cylinder), the delivery one upwards
/// (into the tank). They open by themselves from the pressure difference, like
/// reed valves.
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

/// Starter: shaft joint motor below 40 rpm, only for the first 8 s (like a held
/// ignition key). Returns the rule index.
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
    // Starter as rule 0 (tests remove it): the joint is created in the module, so
    // the module first, then the rule moved to the start of the list.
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

/// Inline 4-cylinder engine from the same modules: crank discs coupled 1:1 by a
/// chain (crankshaft), pins at 0°/180°/180°/0°, firing order 1-3-4-2 (cycle
/// phases 0/540/180/360).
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

/// Engine driving a machine: single-cylinder Otto + a belt from the flywheel to
/// a loaded work wheel, engaged by a CLUTCH rule above 220 rpm (disengages when
/// the speed drops).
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



/// Size of the sandbox world (without a reference scene).
pub const SANDBOX_W: usize = 480;
pub const SANDBOX_H: usize = 270;

/// Empty world with a floor.
pub fn empty_world(w: usize, h: usize) -> Grid {
    let mut g = Grid::new(w, h);
    for x in 0..w {
        g.set_material(x, h - 1, Material::Wall);
    }
    g
}

/// Starting world: a floor + a small automated still (mash with a heater driven
/// by a thermostat) as an example of an automation rule.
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

/// Gear: a disc of radius `r` + teeth (cells at radius r+1 every ~3 cells of
/// circumference). Returns the body index.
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

/// Mechanisms demo (player parts only): motor → small gear → large one
/// (reduction, reversed direction) → belt with a clutch (engages after 4 s) →
/// fast pulley; a rack and pinion lifting a weight; a weight on a spring.
pub fn mechanisms_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (240usize, 135usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    let tau = std::f32::consts::TAU;
    // Gear train: driving R=6 and large R=14, meshed.
    let small = gear_body(&mut g, 40, 60, 6, Material::Iron);
    let big = gear_body(&mut g, 40 + 6 + 14 + 2, 60, 14, Material::Copper);
    let pin_small = g.add_revolute_joint(None, small, (40.0, 60.0), None, 5.0).expect("oś");
    g.add_revolute_joint(None, big, (62.0, 60.0), None, 20.0).expect("oś");
    let ratio = -g.body_radius_cells(small) / g.body_radius_cells(big);
    g.add_gear_joint(small, big, ratio).expect("zębatki");
    // Drive motor: permanently on via a rule (time > 0).
    g.add_automation_rule(rule(
        Sensor::Time,
        ThresholdMode::ActivateAbove,
        0.0,
        Actuator::JointMotor { joint: pin_small, speed_rad_s: 60.0 * tau / 60.0, max_torque: 4000.0 },
        None,
    ));
    // Belt: large gear → pulley R=5 far to the right, through a clutch.
    let pulley = gear_body(&mut g, 140, 60, 5, Material::Aluminium);
    g.add_revolute_joint(None, pulley, (140.0, 60.0), None, 2.0).expect("oś");
    let belt_ratio = g.body_radius_cells(big) / g.body_radius_cells(pulley);
    let belt = g.add_gear_joint(big, pulley, belt_ratio).expect("pasek");
    g.set_joint_engaged(belt, false);
    g.add_automation_rule(rule(Sensor::Time, ThresholdMode::ActivateAbove, 4.0, Actuator::Clutch { joint: belt }, None));
    // Lift: pinion R=6 with a motor, a vertical rack on a guide with a weight;
    // limited torque, so it stops and holds when the rack reaches the end stop.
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
    // Weight on a spring hung from a bracket.
    for x in 96..=110 {
        g.set_material(x, 20, steel);
    }
    let bob = block_body(&mut g, 100, 44, 6, 6, Material::Iron);
    g.add_spring_joint(None, (103.0, 21.0), bob, (102.5, 44.0), 3000.0, 30.0).expect("sprężyna");
    // The floor under everything already exists (empty_world); axle brackets for show.
    for (x, y) in [(40, 60), (62, 60), (140, 60), (190, 90)] {
        for yy in y + 2..h - 1 {
            if g.material_at(x, yy) == Material::Empty && yy > y + 16 {
                g.set_material(x, yy, steel);
            }
        }
    }
    (g, (0, 0))
}

// ── More demos (from player parts) ───────────────────────────────────────

/// Fuel tank above the injector feed cell (x, supply_y): an 8×10 tank with a vent
/// in rows 70..79, a line downwards.
/// Shared fuel system: a vented tank above the shaft, a riser to a horizontal
/// manifold (row 82) and drops to the injector feed cells in columns `drops`
/// (bottom of the drop in row `supply_y`). Everything filled with gasoline;
/// the liquid flows by gravity.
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
    // Manifold: a channel in row `row`, walls above and below.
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

/// V2 engine (90°, "L" layout): a vertical and a horizontal cylinder on a shared
/// crank pin. 90° between the cylinders → firing every 270° and 450°.
pub fn engine_v2() -> EngineScene {
    let mut sc = build_engine(Ignition::Spark);
    let fly = sc.flywheel;
    // Horizontal cylinder (left of the shaft) on the shared crank pin (at the top
    // at angle 0); TDC at shaft angle 270° (pin to the left).
    horizontal_cylinder(&mut sc.grid, fly, false, (CX, CY - CRANK_R), 270.0, true, 4.0, 0.0);
    // Two cylinders: a larger shaft load.
    let g = &mut sc.grid;
    g.set_joint_friction(sc.crank_joint, 2.0 * CRANK_LOAD_NM);
    sc.camera = (0, 120);
    sc
}

/// Boxer engine: two opposed horizontal Otto cylinders, crank pins 180° apart
/// (the pistons move as mirror images, inertial forces cancel). Both pistons are
/// at TDC at shaft angle 270°; they fire alternately every 360° (phases 270°
/// and 630° in the 720° cycle).
pub fn engine_boxer() -> EngineScene {
    let mut g = engine_world();
    let (flywheel, crank_joint) = flywheel_on_bearing(&mut g, CX);
    let starter_rule = add_starter(&mut g, flywheel, crank_joint, 20_000.0);
    // Injection with a 6 g dose per cycle (like an injection pump): the same
    // mixture at any rpm. With continuous injection over the window (V2: 4 mm²)
    // the dose falls with rpm; at ~500 rpm φ ≈ 0.3 and the engine misfires. A
    // 16 mm² nozzle manages to deliver the dose in a 150° window at ~650 rpm.
    let (noz, dose) = (16.0, 6.0);
    let piston = horizontal_cylinder(&mut g, flywheel, false, (CX, CY - CRANK_R), 270.0, false, noz, dose);
    horizontal_cylinder(&mut g, flywheel, true, (CX, CY + CRANK_R), 630.0, false, noz, dose);
    // Jeden zbiornik i jedna linia paliwa do obu wtryskiwaczy (x 45 i 195).
    shared_fuel_line(&mut g, &[45, 2 * CX as usize - 45], 190);
    g.set_joint_friction(crank_joint, 2.0 * CRANK_LOAD_NM);
    EngineScene { grid: g, flywheel, piston, crank_joint, starter_rule, camera: (0, 120) }
}

/// Horizontal Otto cylinder by the shaft (left; `right`: mirrored about the
/// shaft axis): liner in rows 190..209, head with valves, ports to the
/// atmosphere, port injection with a tank, spark plug, piston on a guide with a
/// connecting rod to pin `pin` of flywheel `fly`, and timing rules with phase
/// `phase` (the shaft angle in the 720° cycle at which the piston is at
/// compression TDC). `own_fuel`: its own tank and line above the injector
/// (otherwise fed from `shared_fuel_line`), `nozzle_mm2`: the injector nozzle
/// area. Returns the piston index.
#[allow(clippy::too_many_arguments)]
fn horizontal_cylinder(g: &mut Grid, fly: usize, right: bool, pin: (f32, f32), phase: f32, own_fuel: bool, nozzle_mm2: f32, dose_g: f32) -> usize {
    let steel = Material::SteelPipe;
    // Mirror of cells about the shaft axis x = CX (120.5): x → 240 − x.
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
    // Injector in the top wall of the intake port, fed from above.
    let injector = (mx(45), intake.0 - 1);
    g.set_material(injector.0, injector.1, Material::Injector);
    if own_fuel {
        fuel_tank_and_line(g, injector.0, injector.1 - 1, Material::Gasoline);
    }
    // Horizontal piston; connecting rod from the pin to the gudgeon on the inner side.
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

/// Piston compressor driven by an engine: a belt with a clutch from the flywheel
/// to the compressor disc; the clutch engages when the engine runs (> 200 rpm)
/// and the tank pressure is < 4 bar (a pressure switch).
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
    // Air tank above the delivery port (port x 180..183 ends at y=100).
    let (tx0, tx1, ty0, ty1) = (175usize, 226usize, 50usize, 99usize);
    rect(&mut g, tx0, ty0, tx1, ty0, steel);
    rect(&mut g, tx0, ty0, tx0, ty1, steel);
    rect(&mut g, tx1, ty0, tx1, ty1, steel);
    for x in tx0..=tx1 {
        if !(180..=183).contains(&x) {
            g.set_material(x, ty1, steel);
        }
    }
    // 2:1 belt: the compressor turns at half the speed (half the torque on the shaft).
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

/// Windmill: fans blow through a duct onto the lower half of a bladed rotor; a
/// belt transfers the rotation (×4) to a work wheel.
pub fn windmill_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (240usize, 135usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    let (rcx, rcy) = (120i32, 58i32);
    // Rotor: hub R=3 + 4 blades 2×13 (wood: light).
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
    // Duct with fans directing the wind at the lower blades.
    let (cy0, cy1) = (rcy as usize + 2, rcy as usize + 16);
    rect(&mut g, 80, cy0 - 1, 101, cy0 - 1, steel);
    rect(&mut g, 80, cy1 + 1, 101, cy1 + 1, steel);
    // Blower: a FAN actuator (rule always active) forces 40 m/s in a circle r=7 in
    // the duct; the stream hits the lower blades.
    g.add_automation_rule(rule(
        Sensor::Time,
        ThresholdMode::ActivateAbove,
        -1.0,
        Actuator::Pump { x: 90, y: (cy0 + cy1) / 2, radius: 6, vx: 40.0, vy: 0.0 },
        None,
    ));
    // Work wheel behind the belt.
    let pulley = gear_body(&mut g, 200, 58, 5, Material::Aluminium);
    g.add_revolute_joint(None, pulley, (200.0, 58.0), None, 0.05).expect("oś");
    g.add_gear_joint(rotor, pulley, 4.0).expect("pasek");
    (g, (0, 0))
}

/// Overshot water wheel: water from the upper tank flows down a chute onto the
/// scoops on the right side of the wheel; the weight of water in the scoops
/// turns the wheel, the water pours out at the bottom into a basin. No rules:
/// just liquid and a body.
pub fn water_wheel_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (200usize, 150usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    let water = Material::Water;
    let (cx, cy) = (120.0f32, 86.0f32);
    // Wheel: a solid drum R=12, 8 blades to R=20, each ending in a lip on the side
    // of the water flow: shallow scoops at the rim.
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
        // The "behind the blade" direction for clockwise rotation (y down): the water
        // lies there.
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
    // Upper tank x 10..90, y 10..50, outlet at the bottom of the right wall.
    rect(&mut g, 10, 50, 90, 50, steel);
    rect(&mut g, 10, 10, 10, 50, steel);
    rect(&mut g, 90, 10, 90, 45, steel);
    rect(&mut g, 11, 14, 89, 49, water);
    // Chute: bottom y = 50 up to x = 134, an opening in the bottom x 135..138
    // (above the scoops on the right of the wheel), a wall at the end.
    rect(&mut g, 90, 50, 134, 50, steel);
    rect(&mut g, 139, 40, 139, 50, steel);
    // Basin under the wheel.
    rect(&mut g, 60, 140, 190, 140, steel);
    rect(&mut g, 60, 115, 60, 140, steel);
    rect(&mut g, 190, 115, 190, 140, steel);
    (g, (0, 0))
}

/// Pneumatic actuator: compressed air tank (2 bar) → supply valve → vertical
/// cylinder; a piston with a weight (~260 kg) on a guide. Rules: supply open
/// from 1 to 6 s until the piston reaches the top (position sensor); after 6 s
/// the exhaust valve releases the air and the weight falls.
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
    // Cylinder: walls x = 99 and x = 122 (bore 22), bottom y = 125, open top
    // (y < 40). A supply pipe (y 112..115) with a valve in the tank wall, an
    // exhaust pipe with a valve on the right.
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
    // Piston with weight: iron 22×12 cells (y 96..107), a vertical guide, travel up
    // to 50 cells upwards.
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

/// Water pump (piston): a motor turns a crank, the piston displaces water from a
/// chamber filled right up to it and draws it back in. In the chamber floor two
/// check valves: suction (upwards) from a pipe dipped in the lower tank, and
/// delivery (downwards) into a channel with a riser to the upper tank. No
/// timing rules.
pub fn water_pump_demo() -> (Grid, (isize, isize)) {
    let (w, h) = (210usize, 200usize);
    let mut g = empty_world(w, h);
    let steel = Material::SteelPipe;
    let water = Material::Water;
    let (cx, cy, r_crank, rod) = (99.5f32, 40.0f32, 12.0f32, 36.0f32);
    // Crank wheel R = 14 with a pin.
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
    // Piston 20×4 (cells 90..109), gudgeon pin at the crank's bottom position.
    let pin = (cx, cy + r_crank);
    let piston_y = pin.1 + rod;
    let piston = block_body(&mut g, 90, piston_y as i32 - 2, 20, 4, Material::Iron);
    g.add_prismatic_joint(None, piston, (cx, piston_y), (0.0, 1.0), None, 50.0).expect("prowadnica");
    g.add_distance_joint(Some(crank), pin, piston, (cx, piston_y)).expect("korbowód");
    // Cylinder with chamber: walls x 87..89 and 110..112, bottom y = 150.
    rect(&mut g, 87, 60, 89, 150, steel);
    rect(&mut g, 110, 60, 112, 150, steel);
    rect(&mut g, 87, 150, 159, 150, steel);
    rect(&mut g, 90, piston_y as usize + 2, 109, 149, water);
    // Suction valve (upwards) and the suction pipe to the lower tank.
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
    // Delivery valve (downwards) into the channel under the chamber, channel to the right, riser up.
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
    // Upper tank: bottom y = 30 to the right of the riser.
    rect(&mut g, 164, 30, 205, 30, steel);
    rect(&mut g, 205, 5, 205, 30, steel);
    // Drive: a motor on the crank bearing (rule always active).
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

/// Eccentric shaft centre, generating radius (rotor centre → apex) and
/// eccentricity [cells]. K = R/e = 6, as in Mazda engines (≈ 6–7).
const WK_O: (i32, i32) = (120, 148);
const WK_R: f32 = 24.0;
const WK_E: i32 = 4;
/// How far the rotor apex reaches past the housing curve [cells]. The rotor is
/// a body without collision, so it enters wall cells; thanks to that it covers
/// whole gas cells at the wall and seals the chambers (with the clearance
/// needed for contacts, a ~1 cell gap let almost all of the compression through).
const WK_APEX_REACH: f32 = 0.8;
/// Combustion recess in the middle of each rotor flank: half-width [degrees
/// around the rotor centre] and depth [cells]; sets the compression ratio.
const WK_RECESS_DEG: f32 = 14.0;
const WK_RECESS_DEPTH: f32 = 1.5;
/// Rotor flank cut [cells]: full beyond ±(KEEP + BLEND) degrees from the apex,
/// growing smoothly from ±KEEP (no step at the edge: a sharp "shoulder" moving
/// along the wall jerked the gas).
const WK_FLANK_CUT: f32 = 2.0;
const WK_APEX_KEEP_DEG: f32 = 3.0;
const WK_APEX_BLEND_DEG: f32 = 15.0;
/// Eccentric pin radius (the shaft body) [cells].
const WK_JOURNAL_R: i32 = 6;
/// Governor: injection only below this shaft speed (the TARGET RPM slider changes
/// it up to 600). The rotor is a body without collision, so the gas step is split
/// by the full speed of its edge (up to 32 substeps); a faster-spinning Wankel
/// costs proportionally more time per tick.
const WK_MAX_RPM: f32 = 300.0;
/// Dosed injection into the intake port (chamber ≈ an Otto cylinder, firing every
/// shaft revolution, like two four-stroke cylinders).
const WK_NOZZLE_MM2: f32 = 16.0;
const WK_DOSE_G: f32 = 6.0;

/// Housing: epitrochoid P(α) = (R cos α + e cos 3α, R sin α + e sin 3α) in the
/// design frame, rotated by 90° (long axis vertical): world = O + (−p.y, p.x).
struct Epitrochoid {
    pts: Vec<(f32, f32)>,
    /// Outward normals at the points.
    nrm: Vec<(f32, f32)>,
    /// Polar angle of the points (increasing: the curve is star-shaped about O).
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

    /// Index of the curve point with the polar angle nearest `psi`.
    fn index_at_polar(&self, psi: f32) -> usize {
        let psi = psi.rem_euclid(std::f32::consts::TAU);
        // polar starts at 0 and increases monotonically to 2π.
        self.polar.partition_point(|&q| q < psi) % Self::N
    }

    /// Signed distance [cells] of a world point from the curve (negative inside).
    /// Far from the curve, a radial approximation (enough for thresholds on the
    /// order of a cell).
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

/// Housing cells: walls with centres 0..5 cells outside the curve.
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

/// Rotor cells (relative to its centre, body angle 0): all that stay
/// ≤ WK_APEX_REACH past the housing curve at every shaft position, with cut
/// flanks and a combustion recess in the middle of each flank.
fn wankel_rotor_cells(ep: &Epitrochoid) -> Vec<(i32, i32)> {
    let e = WK_E as f32;
    let n = WK_R as i32 + 1;
    let steps = 720;
    let poses: Vec<(f32, f32, f32, f32)> = (0..steps)
        .map(|k| {
            let phi = k as f32 / steps as f32 * std::f32::consts::TAU;
            // The shaft turns 3× faster than the rotor; the eccentric at angle 0 points
            // down (+y).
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
    // Rotor flanks cut by WK_FLANK_CUT away from the apexes (the apexes stay full:
    // they seal the chambers), a combustion recess in the middle of each flank. At
    // angle 0 the apexes point at 90°, 210°, 330°, the flank centres at 30°, 150°,
    // 270° (y down).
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
            // The cut grows smoothly from the apex (no step at the edge).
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

/// Wankel (rotary) engine: a triangular rotor in an epitrochoid housing, an
/// eccentric pin (the shaft body on a bearing at O), the rotor on the pin (a
/// joint) and a 1:3 gear (the rotor turns 3× slower than the shaft, instead of a
/// fixed housing gear and rotor teeth), a 1:1 chain to a flywheel below the
/// housing. Intake and exhaust ports in the housing rim (on the left) are opened
/// and closed by the rotor itself, no valves; two spark plugs (leading/trailing)
/// on the right. Each of the three chambers goes through a full Otto cycle per
/// rotor revolution, so it fires once per shaft revolution.
pub fn engine_wankel() -> EngineScene {
    let mut g = engine_world();
    let steel = Material::SteelPipe;
    let ep = Epitrochoid::new();
    wankel_housing(&mut g, &ep);
    let (ox, oy) = WK_O;
    let c = (ox, oy + WK_E);

    // Ports and ducts: intake up-left (α = 135° in the design frame), exhaust
    // down-left (α = 45°), 5 rows high, leftwards to x = 8.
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
    // Plugs (leading/trailing): the first wall cell right of the chamber in rows
    // O.y ± 3, at the waist, where the chamber is at compression TDC.
    let mut plugs = Vec::new();
    for y in [oy - 3, oy + 3] {
        let x = (ox..ox + WK_R as i32).find(|&x| g.material_at(x as usize, y as usize) == steel).expect("ściana obudowy");
        g.set_material(x as usize, y as usize, Material::SparkPlug);
        plugs.push((x as usize, y as usize));
    }
    // Injector in the top wall of the intake duct close to the port (a short fuel
    // path: the governor cuts off faster), the tank above it.
    let injector = (84usize, intake_y - 3);
    g.set_material(injector.0, injector.1, Material::Injector);
    fuel_tank_and_line(&mut g, injector.0, injector.1 - 1, Material::Gasoline);

    // Rotor (cast iron, as in the Mazda) and the eccentric pin.
    let rotor_cells: Vec<RotatingBodyCellSpec> = wankel_rotor_cells(&ep)
        .into_iter()
        .map(|(dx, dy)| RotatingBodyCellSpec { dx: c.0 + dx, dy: c.1 + dy, material: Material::Iron, temperature: 293.15, fuel_fraction: 0.0 })
        .collect();
    let rotor = g.spawn_rotating_body(0.0, 0.0, rotor_cells).expect("wirnik");
    // No collision: the apexes enter the wall (sealing), and the eccentric pin lies
    // on the rotor (no hole: a ring of gas between two bodies rotating at different
    // speeds produced pressure spikes).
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

    // Flywheel below the housing on a 1:1 chain.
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
    // ECU: compression TDC at shaft angle 270° (the eccentric and the rotor flank
    // centre point right, at the plugs); a different chamber every shaft
    // revolution. Injection half a revolution before TDC, spark 5..30° before TDC.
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
