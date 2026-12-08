//! Automation (step 8, spec section 8): sensors + actuators + a simple signal
//! system (continuous values; a sensor threshold switches an actuator).
//! Deliberately NOT a full scripting language: the spec says outright that a
//! simple node graph ("sensor -> threshold -> actuator") is enough to start.
//!
//! This module holds the definitions (Sensor/Actuator/AutomationRule); reading
//! sensors and applying an actuator's effect lives in world::grid::Grid, because
//! it needs direct access to the SoA fields (temperature/pressure/material/
//! velocity); the same split of responsibility as simulation::heat /
//! simulation::combustion (formulas here, data there).

/// Reads a continuous value from the world. Units depend on the type: K for
/// temperature, Pa for pressure, 0..1 for liquid level, degrees [0, 360) for a
/// body angle, rpm for rotational speed, cells for position.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum Sensor {
    Temperature { x: usize, y: usize },
    Pressure { x: usize, y: usize },
    /// Fraction of liquid cells in the vertical column [y_top, y_bottom] under x.
    LiquidLevel { x: usize, y_top: usize, y_bottom: usize },
    /// Body angle in degrees [0, period): a "crankshaft position sensor"; a period
    /// of 720° = a camshaft sensor (a four-stroke cycle is two revolutions).
    BodyAngle { body: usize, period_deg: f32 },
    /// Body rotational speed [rpm].
    BodyRpm { body: usize },
    /// Position of the body's centre of mass [cells].
    BodyPositionX { body: usize },
    BodyPositionY { body: usize },
    /// Simulation time since the scene started [s] (sequences, e.g. a starter only
    /// for the first seconds).
    Time,
    /// Joint length [cells]: the distance between its attachment points; guide
    /// extension, spring length (e.g. the position of centrifugal governor weights
    /// on their guides).
    JointLength { joint: usize },
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum Actuator {
    /// Gas valve: active = OPEN. Acts on the whole connected group of valve cells
    /// (Valve/ValveOpen) containing (x, y).
    Valve { x: usize, y: usize },
    /// Heater: energy distributed by the cells' actual heat capacity.
    Heater { x: usize, y: usize, radius: isize, power_watts: f32 },
    /// Forces gas velocity within a radius (fan).
    Pump { x: usize, y: usize, radius: isize, vx: f32, vy: f32 },
    /// Spark plug: when the signal switches on (edge), a hot ignition kernel in the
    /// gas by the plug.
    Spark { x: usize, y: usize },
    /// Injector: while active, sprays liquid fuel from the adjacent cell; flow from
    /// the orifice equation ṁ = C_d·A·√(2ρ·Δp).
    /// `dose_g` > 0 (rule on a crank angle window): dose per cycle [g], spread over
    /// the window in proportion to shaft rotation, so it does not depend on rpm
    /// (like an injection pump); the nozzle still limits the flow. 0: continuous
    /// injection over the whole window (the dose falls with rpm).
    Injector { x: usize, y: usize, nozzle_area_mm2: f32, rail_pressure_bar: f32, dose_g: f32 },
    /// Joint motor (e.g. a starter): active = on.
    JointMotor { joint: usize, speed_rad_s: f32, max_torque: f32 },
    /// Clutch of a transmission (gear, belt, rack): active = engaged.
    Clutch { joint: usize },
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum ThresholdMode {
    /// Actuator active when the sensor value > threshold.
    ActivateAbove,
    /// Actuator active when the sensor value < threshold.
    ActivateBelow,
    /// Active in the window [from, to]; when from > to the window wraps through zero
    /// (e.g. angle 340°…20°).
    Window { from: f32, to: f32 },
}

impl ThresholdMode {
    pub fn is_active(self, value: f32, threshold: f32) -> bool {
        match self {
            ThresholdMode::ActivateAbove => value > threshold,
            ThresholdMode::ActivateBelow => value < threshold,
            ThresholdMode::Window { from, to } => {
                if from <= to {
                    value >= from && value <= to
                } else {
                    value >= from || value <= to
                }
            }
        }
    }
}

/// Extra rule condition (AND): e.g. "inject in the angle window, but only below
/// 120 rpm" (speed governor).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Gate {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct AutomationRule {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
    pub actuator: Actuator,
    /// Optional second condition (both must hold).
    #[serde(default)]
    pub gate: Option<Gate>,
    /// Rule enabled (the player can disable it, e.g. a manual starter).
    pub enabled: bool,
}

/// Actuator in the v2/v3 scene format (injector without a dose); variant order
/// as in `Actuator` (bincode encodes the variant number).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum ActuatorV3 {
    Valve { x: usize, y: usize },
    Heater { x: usize, y: usize, radius: isize, power_watts: f32 },
    Pump { x: usize, y: usize, radius: isize, vx: f32, vy: f32 },
    Spark { x: usize, y: usize },
    Injector { x: usize, y: usize, nozzle_area_mm2: f32, rail_pressure_bar: f32 },
    JointMotor { joint: usize, speed_rad_s: f32, max_torque: f32 },
    Clutch { joint: usize },
}

impl From<ActuatorV3> for Actuator {
    fn from(a: ActuatorV3) -> Self {
        match a {
            ActuatorV3::Valve { x, y } => Actuator::Valve { x, y },
            ActuatorV3::Heater { x, y, radius, power_watts } => Actuator::Heater { x, y, radius, power_watts },
            ActuatorV3::Pump { x, y, radius, vx, vy } => Actuator::Pump { x, y, radius, vx, vy },
            ActuatorV3::Spark { x, y } => Actuator::Spark { x, y },
            ActuatorV3::Injector { x, y, nozzle_area_mm2, rail_pressure_bar } => Actuator::Injector { x, y, nozzle_area_mm2, rail_pressure_bar, dose_g: 0.0 },
            ActuatorV3::JointMotor { joint, speed_rad_s, max_torque } => Actuator::JointMotor { joint, speed_rad_s, max_torque },
            ActuatorV3::Clutch { joint } => Actuator::Clutch { joint },
        }
    }
}

/// Rule in the v3 scene format (actuator without an injection dose).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct AutomationRuleV3 {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
    pub actuator: ActuatorV3,
    pub gate: Option<Gate>,
    pub enabled: bool,
}

impl From<AutomationRuleV3> for AutomationRule {
    fn from(r: AutomationRuleV3) -> Self {
        AutomationRule { sensor: r.sensor, threshold: r.threshold, mode: r.mode, actuator: r.actuator.into(), gate: r.gate, enabled: r.enabled }
    }
}

/// Rule in the v2 scene format (no `enabled`), for loading old saves.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct AutomationRuleV2 {
    pub sensor: Sensor,
    pub threshold: f32,
    pub mode: ThresholdMode,
    pub actuator: ActuatorV3,
    pub gate: Option<Gate>,
}

impl From<AutomationRuleV2> for AutomationRule {
    fn from(r: AutomationRuleV2) -> Self {
        AutomationRule { sensor: r.sensor, threshold: r.threshold, mode: r.mode, actuator: r.actuator.into(), gate: r.gate, enabled: true }
    }
}
