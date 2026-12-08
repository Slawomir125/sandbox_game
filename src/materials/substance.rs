#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum Material {
    Empty = 0,
    Sand = 1,
    Water = 2,
    Wall = 3,
    Wood = 4,
    Ash = 5,
    Rubble = 6,
    Iron = 7,
    Copper = 8,
    /// Aluminium: the best k/ρ ratio (α = 9.7e-5 m²/s vs iron 2.3e-5), lighter.
    /// Ideal for light heat exchangers.
    Aluminium = 9,
    /// Steel pipe: a conduit for hot fluids/gases. k=50, strong, non-flammable.
    SteelPipe = 10,
    /// Plastic pipe: thermal insulation. k=0.2, melts at 420K.
    PlasticPipe = 11,
    /// Ice: plateau at 273K, melts absorbing latent heat (334 kJ/kg).
    Ice = 12,
    /// Liquid nitrogen: 77K, boils on contact with heat, evaporates to N₂.
    LiquidNitrogen = 13,
    /// Pump: moves gas and liquid in its working direction.
    /// Direction in fuel_fraction: 0=right 1=left 2=down 3=up.
    Pump = 14,
    /// Gunpowder: contains its own oxidiser, detonates at 430K, releasing hot
    /// gases (a pressure wave).
    Gunpowder = 15,
    /// Gasoline: a volatile liquid (surrogate: isooctane), evaporates easily;
    /// burns as vapour in the gas.
    Gasoline = 16,
    /// Coal: solid fuel, harder to ignite than wood.
    Coal = 17,
    /// Diesel fuel: a low-volatility liquid (surrogate: n-dodecane), its vapour
    /// auto-ignites easily (high cetane number).
    Diesel = 18,
    /// Gas valve, closed (steel poppet, impermeable).
    /// Opened by an automation signal (Valve actuator) → `ValveOpen`.
    Valve = 19,
    /// Gas valve, open: the cell lets gas through (behaves like gas), but remembers
    /// it is a valve and can close again.
    ValveOpen = 20,
    /// Spark plug: on signal creates a hot ignition kernel in the adjacent gas.
    SparkPlug = 21,
    /// Injector (unit injector): on signal sprays liquid fuel from the adjacent cell
    /// into the gas on the other side.
    Injector = 22,
    /// Check valve, closed. Opens by itself when the pressure before it exceeds the
    /// pressure after it (flow direction in fuel_fraction: 0=right 1=left 2=down
    /// 3=up), closes when the flow reverses.
    CheckValve = 23,
    /// Check valve, open: lets gas through in the flow direction.
    CheckValveOpen = 24,
    /// Void left by liquid displaced by a body (the volume of a body submerged in
    /// liquid). A wall for gas; outside the body, a "hole" that liquid fills.
    /// Not placeable by the player.
    BodyVoid = 25,
}

/// Void left by liquid displaced by a body.
pub fn is_body_void(m: Material) -> bool {
    m == Material::BodyVoid
}

/// A valve of any kind in the open state (a gas cell that remembers it is a
/// valve).
pub fn is_open_valve(m: Material) -> bool {
    matches!(m, Material::ValveOpen | Material::CheckValveOpen)
}

/// Liquids: move by the liquid automaton, evaporate, can boil.
pub fn is_liquid(m: Material) -> bool {
    matches!(m, Material::Water | Material::Gasoline | Material::Diesel | Material::LiquidNitrogen)
}

#[derive(Clone, Copy, Debug)]
pub struct MaterialProps {
    pub thermal_conductivity: f32,
    pub specific_heat: f32,
    pub density: f32,
    pub movable: bool,
    pub is_gas: bool,
    pub flammable: bool,
    pub ignition_temperature: f32,
    pub fuel_energy_density: f32,
    pub oxygen_required_per_kg_fuel: f32,
    pub destruction_threshold_pa: f32,
    pub base_color: [u8; 4],
}
