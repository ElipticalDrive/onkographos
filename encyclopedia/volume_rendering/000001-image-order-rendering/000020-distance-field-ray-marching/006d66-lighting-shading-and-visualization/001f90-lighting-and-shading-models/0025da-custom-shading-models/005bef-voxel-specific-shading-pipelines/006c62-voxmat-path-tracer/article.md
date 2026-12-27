# Voxmat Path Tracer

Also called: Voxmat real-time path tracer, per-voxel PBR path tracer

## Overview
A real-time path tracer for per-voxel PBR and global illumination, implemented in GLSL fragment shaders [S1, unofficial]. It renders voxel models defined by 3D textures, supporting emission, metallic/roughness, transmission, and refraction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   Voxel grid position $\mathbf{v}$ (integer coordinates) [S1, unofficial].
    *   Surface normal $\mathbf{n}$ at the voxel surface [S1, unofficial].
    *   View direction $\mathbf{v}_{dir}$ (from surface to camera) [S1, unofficial].
    *   Random state for sampling [S1, unofficial].
    *   Uniforms: `u_vol_color` (sampler3D, per-voxel RGBA, alpha=filled), `u_vol_mat` (usampler3D, per-voxel material row index), `u_materials` (sampler2D, material table), `u_env` (sampler2D, equirectangular environment map), `u_gi` (sampler2D, irradiance atlas), `u_dims` (ivec3, grid size), `u_max_steps` (int), `u_max_trans_depth` (int), `u_gi_scale` (float), `u_glass_density` (float), `u_env_mode` (int: 0=ambient, 1=texture, 2=procedural sky), `u_env_intensity` (float), `u_env_flip_h/v` (bool), `u_ambient` (vec3) [S1, unofficial].
*   **Outputs:**
    *   Final radiance color (vec3) [S1, unofficial].

**Data Structures:**
*   **Material Table (`u_materials`):** A 2D texture where each material row $r$ consists of 4 texels (columns 0-3) [S1, unofficial]:
    *   Texel 0: `albedo.rgb`, `useVoxelColor` flag in `.a` [S1, unofficial].
    *   Texel 1: `metallic`, `roughness`, `transmission`, `ior` [S1, unofficial].
    *   Texel 2: `emission.rgb`, `emissionStrength` in `.a` [S1, unofficial].
    *   Texel 3: `emissionUsesVoxelColor` flag in `.x`, unused flags in `.yzw` [S1, unofficial].
*   **Irradiance Cache Atlas (`u_gi`):** A 2D texture storing indirect lighting [S1, unofficial]. One texel per (voxel, face) [S1, unofficial]. Six face slabs are stacked vertically [S1, unofficial]. Face indices: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z [S1, unofficial]. The coordinate mapping is:
    $$ \text{atlas\_coord}(\mathbf{v}, \text{face}) = \text{ivec2}(\mathbf{v}.x, \mathbf{v}.y + \mathbf{v}.z \cdot u\_dims.y + \text{face} \cdot (u\_dims.y \cdot u\_dims.z)) $$
    [S1, unofficial].
*   **Voxel Grid (`u_vol_color`, `u_vol_mat`):** 3D textures storing per-voxel color/alpha (filled status) and material row index [S1, unofficial].

**Parameters:**
*   `EPS`: $2 \times 10^{-3}$ (ray marching epsilon) [S1, unofficial].
*   `PI`: $3.14159265359$ [S1, unofficial].
*   `u_max_steps`: Maximum ray marching steps [S1, unofficial].
*   `u_max_trans_depth`: Maximum transmission/refraction depth [S1, unofficial].
*   `u_glass_density`: Controls absorption in transparent materials [S1, unofficial].

**Algorithm Steps:**
1.  **Fetch Material Properties:** Get material row index $r$ from `u_vol_mat` at voxel $\mathbf{v}$ [S1, unofficial]. Fetch 4 texels from `u_materials` at row $r$, columns 0-3 [S1, unofficial]. Convert albedo from sRGB to linear using `to_linear` [S1, unofficial]. If `useVoxelColor` flag (texel0.a > 0.5) is set, multiply linear albedo by voxel color (also linearized) [S1, unofficial]. Clamp roughness to $[0.02, 1.0]$ [S1, unofficial]. Set IOR to $\max(\text{texel1.w}, 1.0)$ [S1, unofficial]. If `emissionUsesVoxelColor` flag (texel3.x > 0.5) is set, multiply emission by voxel color; otherwise use texel2.rgb [S1, unofficial]. Multiply emission by `emissionStrength` (texel2.a) [S1, unofficial].
2.  **Sample Environment:** If `u_env_mode` is 0, return `u_ambient` [S1, unofficial]. If 2, return `procedural_sky(d) * u_env_intensity` [S1, unofficial]. If 1, convert direction $\mathbf{d}$ to spherical coordinates: $u = \text{atan}(\mathbf{d}.y, \mathbf{d}.x) / (2.0 \cdot \text{PI}) + 0.5$, $v = \text{acos}(\text{clamp}(\mathbf{d}.z, -1.0, 1.0)) / \text{PI}$ [S1, unofficial]. Apply horizontal/vertical flips if `u_env_flip_h/v` is true [S1, unofficial]. Sample `u_env` at $(u, v)$ and multiply by `u_env_intensity` [S1, unofficial].
3.  **Procedural Sky Sampling (if `u_env_mode` == 2):** Horizon color $\mathbf{c}_{horizon} = (0.90, 0.94, 1.00)$, Zenith $\mathbf{c}_{zenith} = (0.22, 0.42, 0.85)$, Ground $\mathbf{c}_{ground} = (0.34, 0.32, 0.30)$ [S1, unofficial]. For $\mathbf{d}.z \ge 0.0$, mix horizon and zenith using $\text{pow}(\text{clamp}(\mathbf{d}.z, 0.0, 1.0), 0.55)$ [S1, unofficial]. For $\mathbf{d}.z < 0.0$, mix horizon and ground using $\text{clamp}(-\mathbf{d}.z \cdot 2.5, 0.0, 1.0)$ [S1, unofficial]. Add sun disk: $\mathbf{s} = \text{normalize}((0.55, 0.35, 0.75))$ [S1, unofficial]. Add specular highlights: $\mathbf{c}_{spec1} = (1.0, 0.96, 0.85) \cdot \text{pow}(\max(\text{dot}(\mathbf{d}, \mathbf{s}), 0.0), 1500.0) \cdot 8.0$ and $\mathbf{c}_{spec2} = (1.0, 0.90, 0.72) \cdot \text{pow}(\max(\text{dot}(\mathbf{d}, \mathbf{s}), 0.0), 12.0) \cdot 0.25$ [S1, unofficial].
4.  **Compute Direct Lighting:** Sample environment for direct light direction $\mathbf{l}$ using GGX microfacet sampling [S1, unofficial]. Compute Smith geometry function: $k = \text{roughness}^2 \cdot 0.5$ [S1, unofficial]. $G = g_{\text{schlick}}(\mathbf{n} \cdot \mathbf{v}_{dir}, k) \cdot g_{\text{schlick}}(\mathbf{n} \cdot \mathbf{l}, k)$ where $g_{\text{schlick}}(x, k) = x / (x(1-k) + k)$ [S1, unofficial]. Compute Fresnel: If metallic, $F = F_0 + (1-F_0)(1-\mathbf{n} \cdot \mathbf{v}_{dir})^5$ [S1, unofficial]. If dielectric, $R_0 = ((1-\text{ior})/(1+\text{ior}))^2$, $F = R_0 + (1-R_0)(1-\text{clamp}(\mathbf{n} \cdot \mathbf{v}_{dir}, 0.0, 1.0))^5$ [S1, unofficial]. Radiance contribution: $\mathbf{L}_{direct} = (\mathbf{c}_{albedo}/\pi) \cdot G \cdot F \cdot \text{env\_sample}(\mathbf{l}) \cdot \max(\mathbf{n} \cdot \mathbf{l}, 0.0)$ [S1, unofficial].
5.  **Compute Indirect Lighting (Irradiance Cache):** Determine face index $f$ from normal $\mathbf{n}$: $a = |\mathbf{n}|$ [S1, unofficial]. If $a.x$ is max, return 0 if $\mathbf{n}.x > 0$ else 1 [S1, unofficial]. Else if $a.y$ is max, return 2 if $\mathbf{n}.y > 0$ else 3 [S1, unofficial]. Else return 4 if $\mathbf{n}.z > 0$ else 5 [S1, unofficial]. Map face index to normal vector: 0:(1,0,0), 1:(-1,0,0), 2:(0,1,0), 3:(0,-1,0), 4:(0,0,1), 5:(0,0,-1) [S1, unofficial]. Compute atlas coordinate $\mathbf{c}_{atlas} = \text{atlas\_coord}(\mathbf{v}, f)$ [S1, unofficial]. Read irradiance: $\mathbf{L}_{indirect} = \text{texelFetch}(u\_gi, \mathbf{c}_{atlas}, 0).rgb \cdot u\_gi\_scale$ [S1, unofficial].
6.  **Handle Transmission/Refraction:** If `transmission` > 0, trace ray through voxel [S1, unofficial]. Check bounds with `in_bounds(c)` which verifies $0 \le c < u\_dims$ [S1, unofficial]. Check if filled with `filled(c)` which checks `texelFetch(u_vol_color, c, 0).a > 0.001` [S1, unofficial]. Get transmission coefficient from material table (column 1) [S1, unofficial]. Apply absorption based on `u_glass_density` and distance [S1, unofficial]. Recursively trace or sample environment for transmitted direction [S1, unofficial].
7.  **Final Color:** $\mathbf{L}_{final} = \mathbf{L}_{direct} + \mathbf{L}_{indirect} + \mathbf{c}_{emission} + \mathbf{L}_{transmission}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def pcg(state):
    state = state * 747796405 + 2891336453
    word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737
    return (word >> 22) ^ word, state

def random01(state):
    val, state = pcg(state)
    return val / 4294967296.0, state

def texture_fetch_3d(tex, coord):
    """Standard 3D texture lookup [G]."""
    return tex[coord]

def texture_fetch_2d(tex, coord):
    """Standard 2D texture lookup [G]."""
    return tex[coord]

def to_linear(c):
    """sRGB to linear conversion [G]."""
    return [max(x, 0.0) ** 2.2 for x in c]

def mix(a, b, t):
    return [a[i] + t * (b[i] - a[i]) for i in range(3)]

def clamp(x, mn, mx):
    return max(mn, min(mx, x))

def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def normalize(v):
    l = math.sqrt(sum(x*x for x in v))
    return [x/l for x in v]

def abs_vec(v):
    return [abs(x) for x in v]

def face_of(n):
    a = abs_vec(n)
    if a[0] >= a[1] and a[0] >= a[2]:
        return 0 if n[0] > 0 else 1
    elif a[1] >= a[0] and a[1] >= a[2]:
        return 2 if n[1] > 0 else 3
    else:
        return 4 if n[2] > 0 else 5

def build_basis(n):
    if abs(n[2]) < 0.999:
        ref = [0.0, 0.0, 1.0]
    else:
        ref = [1.0, 0.0, 0.0]
    tangent = normalize([ref[i] - n[i] * dot(ref, n) for i in range(3)])
    bitangent = cross(n, tangent)
    return tangent, bitangent

def procedural_sky(d):
    c_horizon = [0.90, 0.94, 1.00]
    c_zenith = [0.22, 0.42, 0.85]
    c_ground = [0.34, 0.32, 0.30]
    sun = normalize([0.55, 0.35, 0.75])
    
    if d[2] >= 0.0:
        t = pow(clamp(d[2], 0.0, 1.0), 0.55)
        sky = mix(c_horizon, c_zenith, t)
    else:
        t = clamp(-d[2] * 2.5, 0.0, 1.0)
        sky = mix(c_horizon, c_ground, t)
        
    spec1 = [1.0, 0.96, 0.85]
    spec2 = [1.0, 0.90, 0.72]
    dot_sd = max(dot(d, sun), 0.0)
    spec1 = [spec1[i] * pow(dot_sd, 1500.0) * 8.0 for i in range(3)]
    spec2 = [spec2[i] * pow(dot_sd, 12.0) * 0.25 for i in range(3)]
    
    return [sky[i] + spec1[i] + spec2[i] for i in range(3)]

def sample_environment(d):
    if u_env_mode == 0:
        return u_ambient
    elif u_env_mode == 2:
        return [procedural_sky(d)[i] * u_env_intensity for i in range(3)]
    else:
        u = math.atan2(d[1], d[0]) / (2.0 * PI) + 0.5
        v = math.acos(clamp(d[2], -1.0, 1.0)) / PI
        if u_env_flip_h: u = 1.0 - u
        if u_env_flip_v: v = 1.0 - v
        return [texture_fetch_2d(u_env, (u, v))[i] * u_env_intensity for i in range(3)]

def voxmat_path_tracer(v, n, v_dir, random_state):
    # 1. Fetch Material Properties
    r = texture_fetch_3d(u_vol_mat, v)[0]
    t0 = texture_fetch_2d(u_materials, (0, r))
    t1 = texture_fetch_2d(u_materials, (1, r))
    t2 = texture_fetch_2d(u_materials, (2, r))
    t3 = texture_fetch_2d(u_materials, (3, r))

    albedo = to_linear(t0[:3])
    if t0[3] > 0.5:
        albedo = [albedo[i] * to_linear(texture_fetch_3d(u_vol_color, v)[i]) for i in range(3)]

    roughness = clamp(t1[1], 0.02, 1.0)
    ior = max(t1[3], 1.0)
    metallic = t1[0]
    transmission = t1[2]

    emission = t2[:3]
    if t3[0] > 0.5:
        emission = [emission[i] * to_linear(texture_fetch_3d(u_vol_color, v)[i]) for i in range(3)]
    emission = [emission[i] * t2[3] for i in range(3)]

    # 2. Sample Environment
    env_color = sample_environment(v_dir)

    # 3. Direct Lighting (GGX Sampling)
    u1, random_state = random01(random_state)
    u2, random_state = random01(random_state)
    a = max(roughness * roughness, 1e-3)
    phi = 2.0 * PI * u1
    cos_theta = math.sqrt((1.0 - u2) / (1.0 + (a * a - 1.0) * u2))
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    tangent, bitangent = build_basis(n)
    l_dir = normalize([tangent[i] * (sin_theta * math.cos(phi)) + bitangent[i] * (sin_theta * math.sin(phi)) + n[i] * cos_theta for i in range(3)])
    
    # Smith Geometry
    k = (roughness * roughness) * 0.5
    ndv = max(dot(n, v_dir), 0.0)
    ndl = max(dot(n, l_dir), 0.0)
    g_schlick = lambda ndx, k: ndx / (ndx * (1.0 - k) + k)
    G = g_schlick(ndv, k) * g_schlick(ndl, k)

    # Fresnel
    f0 = [0.04 * (1.0 - metallic) + albedo[i] * metallic for i in range(3)]
    if metallic:
        F = [f0[i] + (1.0 - f0[i]) * pow(1.0 - ndv, 5.0) for i in range(3)]
    else:
        r0 = pow((1.0 - ior) / (1.0 + ior), 2.0)
        F = [r0 + (1.0 - r0) * pow(1.0 - clamp(ndv, 0.0, 1.0), 5.0) for i in range(3)]

    L_direct = [(albedo[i] / PI) * G * F[i] * env_color[i] * ndl for i in range(3)]

    # 4. Indirect Lighting (Irradiance Cache)
    face = face_of(n)
    atlas_coord = (v[0], v[1] + v[2] * u_dims[1] + face * (u_dims[1] * u_dims[2]))
    L_indirect = [texture_fetch_2d(u_gi, atlas_coord)[i] * u_gi_scale for i in range(3)]

    # 5. Transmission (Simplified)
    L_transmission = [0.0, 0.0, 0.0]
    if transmission > 0.0:
        # Sources do not provide the full ray marching loop for transmission [S1, unofficial]
        pass

    return [L_direct[i] + L_indirect[i] + emission[i] + L_transmission[i] for i in range(3)]
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Real-time on modern GPUs due to the use of fragment shaders and irradiance caching [S1, unofficial]. Performance scales with grid resolution and `u_max_steps` [S1, unofficial].
*   **Strengths:** Physically accurate materials (PBR), global illumination via irradiance cache, support for complex materials (metallic, roughness, transmission) [S1, unofficial].
*   **Limitations:** Limited to voxel grids, irradiance cache may have artifacts if not updated frequently, transmission requires ray marching which can be expensive [S1, unofficial].
*   **When to use:** Real-time voxel-based applications requiring PBR and global illumination [S1, unofficial].
*   **When not to use:** Non-voxel scenes, offline rendering where higher quality path tracing is acceptable [S1, unofficial].

## Background
The method is implemented in GLSL fragment shaders within the Voxmat editor's render panel, which previews models with global illumination [S1, unofficial]. Lighting sources include an HDRI image, a procedural sky, or a flat ambient colour [S1, unofficial]. The preview can be detached into its own window [S1, unofficial].

## Sources
[S1] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
