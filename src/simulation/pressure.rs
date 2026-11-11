//! Stałe otoczenia dla solvera gazu (`world/grid/fluid.rs`). Sam solver jest
//! ściśliwy i wieloskładnikowy — ciśnienie wynika z równania stanu gazu
//! doskonałego (`simulation::species::pressure`), nie z osobnego pola.

/// Domyślne ciśnienie otoczenia — 1 atm (w najniższym wierszu świata;
/// wyżej ciśnienie maleje hydrostatycznie).
pub const DEFAULT_AMBIENT_PRESSURE_PA: f32 = 101_325.0;

/// Domyślne przyspieszenie grawitacyjne.
pub const DEFAULT_GRAVITY_M_S2: f32 = 9.81;
