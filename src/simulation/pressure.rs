//! Ambient constants for the gas solver (`world/grid/fluid.rs`). The solver
//! itself is compressible and multi-species: pressure follows from the ideal gas
//! equation of state (`simulation::species::pressure`), not from a separate field.

/// Default ambient pressure: 1 atm (in the bottom row of the world; higher up
/// pressure falls hydrostatically).
pub const DEFAULT_AMBIENT_PRESSURE_PA: f32 = 101_325.0;

/// Default gravitational acceleration.
pub const DEFAULT_GRAVITY_M_S2: f32 = 9.81;
