// Faza 4 (TODO): solver ciśnienia (pętla Jacobiego) na GPU.
//
// UWAGA: ten plik nigdy nie został uruchomiony na prawdziwym GPU — środowisko,
// w którym powstał, nie miało do niego dostępu. Matematyka jest przepisana
// 1:1 z `Grid::cpu_reference_jacobi_solve` (Rust, world/grid.rs), która z
// kolei jest testem dowodzącym zgodności z oryginalnym, sprawdzonym solverem
// CPU (`project()`) — więc SAMA FORMUŁA jest odtworzona z czegoś
// zweryfikowanego. To, co pozostaje niezweryfikowane, to wyłącznie: czy ten
// plik się w ogóle kompiluje jako WGSL, i czy indeksowanie/bindingi po
// stronie Rust (gpu_pressure.rs) faktycznie się z nim zgadzają.
//
// cell_kind: 0 = nieaktywna (skopiuj bez zmian), 1 = gaz aktywny
// (normalna aktualizacja Jacobiego), 2 = ciało stałe aktywne (wymuś 0).

struct Params {
    width: u32,
    height: u32,
    coeff: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> divergence: array<f32>;
@group(0) @binding(2) var<storage, read> cell_kind: array<u32>;
@group(0) @binding(3) var<storage, read> pressure_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> pressure_out: array<f32>;

fn p_neighbor(x: i32, y: i32, self_p: f32) -> f32 {
    if (x < 0 || y < 0 || x >= i32(params.width) || y >= i32(params.height)) {
        return 0.0; // Dirichlet (0) poza siatką
    }
    let i = u32(y) * params.width + u32(x);
    if (cell_kind[i] == 1u) {
        return pressure_in[i];
    }
    return self_p; // ciało stałe / nieaktywna -> Neumann (odbicie)
}

@compute @workgroup_size(8, 8, 1)
fn jacobi_iteration(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return; // margines dispatcha poza siatkę (workgroup_size nie musi dzielić width/height)
    }
    let i = gid.y * params.width + gid.x;
    let kind = cell_kind[i];
    if (kind == 0u) {
        pressure_out[i] = pressure_in[i];
        return;
    }
    if (kind == 2u) {
        pressure_out[i] = 0.0;
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let self_p = pressure_in[i];
    let p_l = p_neighbor(x - 1, y, self_p);
    let p_r = p_neighbor(x + 1, y, self_p);
    let p_u = p_neighbor(x, y - 1, self_p);
    let p_d = p_neighbor(x, y + 1, self_p);
    pressure_out[i] = (p_l + p_r + p_u + p_d - params.coeff * divergence[i]) / 4.0;
}
