// Prosty shader dla UI: kolor wprost z wierzchołka, bez tekstur. Współrzędne
// wejściowe to już NDC (-1..1) — ui.rs przelicza układ panelu na NDC przed
// wysłaniem do bufora, więc ten shader nie musi nic skalować.
//
// Kolory w kodzie UI są w sRGB (tak jak w edytorach grafiki); powierzchnia
// okna jest sRGB, więc zamieniamy je tu na liniowe — inaczej ciemne tła
// wychodziłyby wyblakłe.

struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = vec4<f32>(in.position, 0.0, 1.0);
    out.color = in.color;
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(srgb_to_linear(in.color.rgb), in.color.a);
}
