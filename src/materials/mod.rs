pub mod composition;
pub mod database;
pub mod substance;

pub use composition::SubstanceId;
pub use database::{color_for, properties, tint_with_heat, AMBIENT_TEMPERATURE};
pub use substance::{is_body_void, is_liquid, is_open_valve, Material};
