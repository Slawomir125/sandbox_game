//! Zapis i odczyt scen (krok 6, M6): plik = `SBXSCENE` + wersja (u32 LE) +
//! payload bincode z pełnym stanem siatki, brył, więzów i automatyki.
//! Wczytana scena kontynuuje symulację bit w bit tak samo jak oryginał.

use super::*;
use crate::simulation::falling_body::FallingBody;

const MAGIC: &[u8; 8] = b"SBXSCENE";
const VERSION: u32 = 2;

#[derive(serde::Serialize, serde::Deserialize)]
struct SceneData {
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
    automation_rules: Vec<AutomationRule>,
    automation_prev: Vec<bool>,
    ambient_pressure_pa: f32,
    gravity_m_s2: f32,
    flame_target_k: f32,
    tick: u64,
    chunk_active: Vec<bool>,
    falling_bodies: Vec<FallingBody>,
    rotating_bodies: Vec<RotatingBody>,
    joints: Vec<Joint>,
    /// Objętość gazu z poprzedniego kroku gazu (bryły mogły się od tego
    /// czasu przesunąć — źródło dywergencji następnego kroku).
    phi_prev: Vec<f32>,
    /// Rozgrzewka solvera ciśnienia (ostatnia korekta q) — bez niej
    /// wczytana scena liczyłaby inne iteracje i rozjechała się z oryginałem.
    pcg_q: Vec<f64>,
    pcg_q_range: (u64, u64),
    pcg_q_dt: f64,
    /// Lepkość turbulentna z ostatniego kroku gazu (przewodzenie ciepła na
    /// początku następnego ticku z niej korzysta).
    nu_t: Vec<f32>,
    camera: (i64, i64),
}

impl Grid {
    /// Serializuje scenę (z położeniem kamery) do bajtów.
    pub fn save_scene_bytes(&self, camera: (isize, isize)) -> Vec<u8> {
        let data = SceneData {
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
        };
        let mut out = Vec::with_capacity(64 * self.width * self.height);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend(bincode::serialize(&data).expect("serializacja sceny"));
        out
    }

    /// Odtwarza scenę z bajtów; zwraca siatkę i położenie kamery.
    pub fn load_scene_bytes(bytes: &[u8]) -> Result<(Grid, (isize, isize)), String> {
        if bytes.len() < 12 || &bytes[..8] != MAGIC {
            return Err("to nie jest plik sceny (brak nagłówka SBXSCENE)".into());
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != VERSION {
            return Err(format!("nieobsługiwana wersja sceny: {version} (oczekiwano {VERSION})"));
        }
        let d: SceneData = bincode::deserialize(&bytes[12..]).map_err(|e| format!("uszkodzona scena: {e}"))?;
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
        if d.chunk_active.len() == g.chunk_active.len() {
            g.chunk_active = d.chunk_active;
        }
        g.falling_bodies = d.falling_bodies;
        g.rotating_bodies = d.rotating_bodies;
        g.joints = d.joints;
        g.rebuild_ambient_profile();
        // Odcisk brył w siatce jest funkcją ich położenia — odtwarzamy go
        // bez reakcji gazu (zapisany gaz już mu odpowiada).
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
