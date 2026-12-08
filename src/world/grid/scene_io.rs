//! Scene save and load (step 6, M6): file = `SBXSCENE` + version (u32 LE) +
//! bincode payload with the full state of the grid, bodies, constraints and
//! automation. A loaded scene continues the simulation bit for bit like the original.

use super::*;
use crate::simulation::falling_body::FallingBody;

const MAGIC: &[u8; 8] = b"SBXSCENE";
/// v4: injector with a dose per cycle (`dose_g`).
/// v6: `SceneExt` appended after `SceneData` (bodies without collision). Number 5
/// was taken by the liquid-solve branch (liquid state) and is not handled here.
/// v7: `SceneExt::world_boundary`.
const VERSION: u32 = 7;

/// Data appended since v6 after the `SceneData` payload (old versions lack it).
#[derive(serde::Serialize, serde::Deserialize, Default)]
struct SceneExt {
    /// Per body: true = no collision (`RotatingBody::no_collide`).
    body_no_collide: Vec<bool>,
    /// v7: world boundary (v6: open atmosphere).
    world_boundary: WorldBoundary,
}

/// `SceneExt` in v6.
#[derive(serde::Deserialize)]
struct SceneExtV6 {
    body_no_collide: Vec<bool>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SceneData<R> {
    width: usize,
    height: usize,
    material: Vec<Material>,
    temperature: Vec<f32>,
    fuel_fraction: Vec<f32>,
    latent_energy_buffer: Vec<f32>,
    composition: Vec<Composition>,
    ignition_progress: Vec<f32>,
    heat_release: Vec<f32>,
    gas: Vec<GasState>,
    face_u: Vec<f32>,
    face_v: Vec<f32>,
    pressure: Vec<f32>,
    pressure_peak: Vec<f32>,
    pressure_solved: Vec<f32>,
    automation_rules: Vec<R>,
    automation_prev: Vec<bool>,
    ambient_pressure_pa: f32,
    gravity_m_s2: f32,
    flame_target_k: f32,
    tick: u64,
    chunk_active: Vec<bool>,
    falling_bodies: Vec<FallingBody>,
    rotating_bodies: Vec<RotatingBody>,
    joints: Vec<Joint>,
    /// Gas volume from the previous gas step (bodies may have moved since then,
    /// the source of the next step's divergence).
    phi_prev: Vec<f32>,
    /// Pressure solver warm start (last correction q); without it a loaded scene
    /// would run different iterations and drift away from the original.
    pcg_q: Vec<f64>,
    pcg_q_range: (u64, u64),
    pcg_q_dt: f64,
    /// Turbulent viscosity from the last gas step (heat conduction at the start of
    /// the next tick uses it).
    nu_t: Vec<f32>,
    camera: (i64, i64),
    /// v3: simulation time.
    sim_time_s: f64,
}

/// Format v2 (no `enabled` in rules and no simulation time).
#[derive(serde::Deserialize)]
struct SceneDataV2 {
    width: usize,
    height: usize,
    material: Vec<Material>,
    temperature: Vec<f32>,
    fuel_fraction: Vec<f32>,
    latent_energy_buffer: Vec<f32>,
    composition: Vec<Composition>,
    ignition_progress: Vec<f32>,
    heat_release: Vec<f32>,
    gas: Vec<GasState>,
    face_u: Vec<f32>,
    face_v: Vec<f32>,
    pressure: Vec<f32>,
    pressure_peak: Vec<f32>,
    pressure_solved: Vec<f32>,
    automation_rules: Vec<crate::simulation::automation::AutomationRuleV2>,
    automation_prev: Vec<bool>,
    ambient_pressure_pa: f32,
    gravity_m_s2: f32,
    flame_target_k: f32,
    tick: u64,
    chunk_active: Vec<bool>,
    falling_bodies: Vec<FallingBody>,
    rotating_bodies: Vec<RotatingBody>,
    joints: Vec<Joint>,
    /// Gas volume from the previous gas step (bodies may have moved since then,
    /// the source of the next step's divergence).
    phi_prev: Vec<f32>,
    /// Pressure solver warm start (last correction q); without it a loaded scene
    /// would run different iterations and drift away from the original.
    pcg_q: Vec<f64>,
    pcg_q_range: (u64, u64),
    pcg_q_dt: f64,
    /// Turbulent viscosity from the last gas step (heat conduction at the start of
    /// the next tick uses it).
    nu_t: Vec<f32>,
    camera: (i64, i64),
}

impl SceneDataV2 {
    fn upgrade(self) -> SceneData<AutomationRule> {
        SceneData {
            width: self.width,
            height: self.height,
            material: self.material,
            temperature: self.temperature,
            fuel_fraction: self.fuel_fraction,
            latent_energy_buffer: self.latent_energy_buffer,
            composition: self.composition,
            ignition_progress: self.ignition_progress,
            heat_release: self.heat_release,
            gas: self.gas,
            face_u: self.face_u,
            face_v: self.face_v,
            pressure: self.pressure,
            pressure_peak: self.pressure_peak,
            pressure_solved: self.pressure_solved,
            automation_rules: self.automation_rules.into_iter().map(Into::into).collect(),
            automation_prev: self.automation_prev,
            ambient_pressure_pa: self.ambient_pressure_pa,
            gravity_m_s2: self.gravity_m_s2,
            flame_target_k: self.flame_target_k,
            tick: self.tick,
            chunk_active: self.chunk_active,
            falling_bodies: self.falling_bodies,
            rotating_bodies: self.rotating_bodies,
            joints: self.joints,
            phi_prev: self.phi_prev,
            pcg_q: self.pcg_q,
            pcg_q_range: self.pcg_q_range,
            pcg_q_dt: self.pcg_q_dt,
            nu_t: self.nu_t,
            camera: self.camera,
            sim_time_s: 0.0,
        }
    }
}

impl<R> SceneData<R> {
    /// The same scene with rules converted to the current format.
    fn map_rules<T>(self, f: impl Fn(R) -> T) -> SceneData<T> {
        SceneData {
            width: self.width,
            height: self.height,
            material: self.material,
            temperature: self.temperature,
            fuel_fraction: self.fuel_fraction,
            latent_energy_buffer: self.latent_energy_buffer,
            composition: self.composition,
            ignition_progress: self.ignition_progress,
            heat_release: self.heat_release,
            gas: self.gas,
            face_u: self.face_u,
            face_v: self.face_v,
            pressure: self.pressure,
            pressure_peak: self.pressure_peak,
            pressure_solved: self.pressure_solved,
            automation_rules: self.automation_rules.into_iter().map(f).collect(),
            automation_prev: self.automation_prev,
            ambient_pressure_pa: self.ambient_pressure_pa,
            gravity_m_s2: self.gravity_m_s2,
            flame_target_k: self.flame_target_k,
            tick: self.tick,
            chunk_active: self.chunk_active,
            falling_bodies: self.falling_bodies,
            rotating_bodies: self.rotating_bodies,
            joints: self.joints,
            phi_prev: self.phi_prev,
            pcg_q: self.pcg_q,
            pcg_q_range: self.pcg_q_range,
            pcg_q_dt: self.pcg_q_dt,
            nu_t: self.nu_t,
            camera: self.camera,
            sim_time_s: self.sim_time_s,
        }
    }
}

impl Grid {
    /// Serialises the scene (with the camera position) to bytes.
    pub fn save_scene_bytes(&self, camera: (isize, isize)) -> Vec<u8> {
        let data: SceneData<AutomationRule> = SceneData {
            width: self.width,
            height: self.height,
            material: self.material.clone(),
            temperature: self.temperature.clone(),
            fuel_fraction: self.fuel_fraction.clone(),
            latent_energy_buffer: self.latent_energy_buffer.clone(),
            composition: self.composition.clone(),
            ignition_progress: self.ignition_progress.clone(),
            heat_release: self.heat_release.clone(),
            gas: self.gas.clone(),
            face_u: self.face_u.clone(),
            face_v: self.face_v.clone(),
            pressure: self.pressure.clone(),
            pressure_peak: self.pressure_peak.clone(),
            pressure_solved: self.pressure_solved.clone(),
            automation_rules: self.automation_rules.clone(),
            automation_prev: self.automation_prev.clone(),
            ambient_pressure_pa: self.ambient_pressure_pa,
            gravity_m_s2: self.gravity_m_s2,
            flame_target_k: self.flame_target_k,
            tick: self.tick,
            chunk_active: self.chunk_active.clone(),
            falling_bodies: self.falling_bodies.clone(),
            rotating_bodies: self.rotating_bodies.clone(),
            joints: self.joints.clone(),
            phi_prev: self.phi_prev.clone(),
            pcg_q: self.pressure_scratch.q.clone(),
            pcg_q_range: (self.pressure_scratch.q_range.0 as u64, self.pressure_scratch.q_range.1 as u64),
            pcg_q_dt: self.pressure_scratch.q_dt,
            nu_t: self.pressure_scratch.nu_t.clone(),
            camera: (camera.0 as i64, camera.1 as i64),
            sim_time_s: self.sim_time_s,
        };
        let mut out = Vec::with_capacity(64 * self.width * self.height);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend(bincode::serialize(&data).expect("serializacja sceny"));
        let ext = SceneExt { body_no_collide: self.rotating_bodies.iter().map(|b| b.no_collide).collect(), world_boundary: self.world_boundary };
        out.extend(bincode::serialize(&ext).expect("serializacja sceny"));
        out
    }

    /// Restores a scene from bytes; returns the grid and the camera position.
    pub fn load_scene_bytes(bytes: &[u8]) -> Result<(Grid, (isize, isize)), String> {
        if bytes.len() < 12 || &bytes[..8] != MAGIC {
            return Err("to nie jest plik sceny (brak nagłówka SBXSCENE)".into());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let mut ext = SceneExt::default();
        let d: SceneData<AutomationRule> = match version {
            6 | VERSION => {
                let d: SceneData<AutomationRule> = bincode::deserialize(&bytes[12..]).map_err(|e| format!("uszkodzona scena: {e}"))?;
                let used = bincode::serialized_size(&d).map_err(|e| format!("uszkodzona scena: {e}"))? as usize;
                let tail = bytes.get(12 + used..).unwrap_or(&[]);
                ext = if version == 6 {
                    let v6: SceneExtV6 = bincode::deserialize(tail).map_err(|e| format!("uszkodzona scena: {e}"))?;
                    SceneExt { body_no_collide: v6.body_no_collide, ..Default::default() }
                } else {
                    bincode::deserialize(tail).map_err(|e| format!("uszkodzona scena: {e}"))?
                };
                d
            }
            4 => bincode::deserialize(&bytes[12..]).map_err(|e| format!("uszkodzona scena: {e}"))?,
            3 => {
                // v3: injector without a dose.
                let old: SceneData<crate::simulation::automation::AutomationRuleV3> =
                    bincode::deserialize(&bytes[12..]).map_err(|e| format!("uszkodzona scena: {e}"))?;
                old.map_rules(Into::into)
            }
            2 => {
                // v2: rules without `enabled`, no simulation time at the end.
                let old: SceneDataV2 = bincode::deserialize(&bytes[12..]).map_err(|e| format!("uszkodzona scena: {e}"))?;
                old.upgrade()
            }
            _ => return Err(format!("nieobsługiwana wersja sceny: {version} (oczekiwano {VERSION})")),
        };
        let n = d.width * d.height;
        if d.material.len() != n || d.gas.len() != n || d.face_u.len() != (d.width + 1) * d.height {
            return Err("niespójne rozmiary danych sceny".into());
        }
        let mut g = Grid::new(d.width, d.height);
        g.material = d.material;
        g.temperature = d.temperature;
        g.fuel_fraction = d.fuel_fraction;
        g.latent_energy_buffer = d.latent_energy_buffer;
        g.composition = d.composition;
        g.ignition_progress = d.ignition_progress;
        g.heat_release = d.heat_release;
        g.gas = d.gas;
        g.face_u = d.face_u;
        g.face_v = d.face_v;
        g.pressure = d.pressure;
        g.pressure_peak = d.pressure_peak;
        g.pressure_solved = d.pressure_solved;
        g.automation_rules = d.automation_rules;
        g.automation_prev = d.automation_prev;
        g.ambient_pressure_pa = d.ambient_pressure_pa;
        g.gravity_m_s2 = d.gravity_m_s2;
        g.flame_target_k = d.flame_target_k;
        g.tick = d.tick;
        g.sim_time_s = d.sim_time_s;
        if d.chunk_active.len() == g.chunk_active.len() {
            g.chunk_active = d.chunk_active;
        }
        g.falling_bodies = d.falling_bodies;
        g.rotating_bodies = d.rotating_bodies;
        for (b, &nc) in g.rotating_bodies.iter_mut().zip(&ext.body_no_collide) {
            b.no_collide = nc;
        }
        g.joints = d.joints;
        g.world_boundary = ext.world_boundary;
        g.rebuild_ambient_profile();
        // The bodies' imprint in the grid is a function of their position: we rebuild
        // it without a gas reaction (the saved gas already matches it).
        g.rasterize_bodies_silent();
        if d.phi_prev.len() == n {
            g.phi_prev = d.phi_prev;
        }
        if d.pcg_q.len() == g.pressure_scratch.q.len() {
            g.pressure_scratch.q = d.pcg_q;
            g.pressure_scratch.q_range = (d.pcg_q_range.0 as usize, d.pcg_q_range.1 as usize);
            g.pressure_scratch.q_dt = d.pcg_q_dt;
        }
        if d.nu_t.len() == n {
            g.pressure_scratch.nu_t = d.nu_t;
        }
        Ok((g, (d.camera.0 as isize, d.camera.1 as isize)))
    }

    pub fn save_scene_file(&self, path: &std::path::Path, camera: (isize, isize)) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, self.save_scene_bytes(camera))
    }

    pub fn load_scene_file(path: &std::path::Path) -> Result<(Grid, (isize, isize)), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::load_scene_bytes(&bytes)
    }
}
