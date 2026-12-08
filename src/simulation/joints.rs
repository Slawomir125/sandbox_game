//! Constraints between bodies (step 6, M4) solved by sequential impulses (as in
//! Box2D): several iterations in every physics substep, each correcting
//! velocities to satisfy the constraint, with position drift correction
//! (Baumgarte) and impulse accumulation (warm starting).
//!
//! Types:
//! - **Revolute**: a pin joint between a body and the world or two bodies;
//!   optional motor (target speed, max torque) and bearing friction,
//! - **Prismatic**: a guide: motion only along an axis, rotation locked;
//!   optional travel limits and friction (piston rings),
//! - **Distance**: a rigid rod of fixed length (connecting rod),
//! - **Weld**: a rigid bond of two bodies (shaft + flywheel),
//! - **Gear**: a gear or belt/chain transmission (speed ratio),
//! - **RackPinion**: a pinion with a rack (rotation ↔ linear motion),
//! - **Spring**: a damped spring.

/// Silnik przegubu obrotowego.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Motor {
    /// Target speed [rad/s] (body B relative to A).
    pub speed_rad_s: f32,
    /// Maksymalny moment [N·m].
    pub max_torque: f32,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum JointKind {
    Revolute {
        motor: Option<Motor>,
        /// Bearing friction torque [N·m].
        friction_torque: f32,
    },
    Prismatic {
        /// Axis of motion: in body A's frame (or in the world when A = world),
        /// normalised.
        axis: (f32, f32),
        /// Limits of B's displacement along the axis relative to its position at
        /// creation [m].
        limits: Option<(f32, f32)>,
        /// Friction force along the axis [N].
        friction_force: f32,
        /// Angle of B relative to A at creation [rad] (rotation locked).
        reference_angle: f32,
    },
    Distance {
        length_m: f32,
    },
    Weld {
        /// Angle of B relative to A at creation [rad].
        reference_angle: f32,
    },
    /// Gear: ω_B = ratio·ω_A. Meshed gears: ratio = −r_A/r_B (opposite
    /// directions), belt/chain: +r_A/r_B (same direction).
    /// Positionally θ_B − ratio·θ_A = reference (no drift).
    Gear {
        ratio: f32,
        reference: f32,
        /// Clutch: a disengaged gear transmits no torque.
        engaged: bool,
    },
    /// Rack and pinion: A = wheel (rotation), B = rack (motion along a world
    /// axis): (v_B − v_A)·axis = radius·ω_A; radius is signed (contact side).
    RackPinion {
        axis: (f32, f32),
        radius_m: f32,
        reference: f32,
        engaged: bool,
    },
    /// Damped spring between anchors (a force, not a rigid constraint).
    Spring {
        rest_m: f32,
        /// Stiffness [N/m].
        stiffness: f32,
        /// Damping [N·s/m].
        damping: f32,
    },
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Joint {
    /// Body A (None = the fixed world).
    pub body_a: Option<usize>,
    pub body_b: usize,
    /// Anchor in A: local [m from A's centre of mass] or in the world [m] when A = world.
    pub anchor_a: (f32, f32),
    /// Anchor in B: local [m from B's centre of mass].
    pub anchor_b: (f32, f32),
    pub kind: JointKind,
    /// Accumulated impulses (warm starting): point (2), angle/axis (1), limit/motor (1), friction (1).
    pub(crate) impulse: [f32; 5],
}

impl Joint {
    pub fn new(body_a: Option<usize>, body_b: usize, anchor_a: (f32, f32), anchor_b: (f32, f32), kind: JointKind) -> Self {
        Self { body_a, body_b, anchor_a, anchor_b, kind, impulse: [0.0; 5] }
    }
}
