# Raycasting with Style Transfer and Contour Lines

Also called: FGC_T3 Raycasting, Style-based Volume Raycasting

## Overview
This method performs direct volume ray casting where the color contribution of each sample is determined by a 2D array style texture indexed by surface normals and material indices, rather than by density alone [S1, unofficial]. It optionally enhances structural clarity by applying contour lines based on curvature and view angle approximations [S1, unofficial]. It builds on [Style Transfer and Illustrative Rendering](13031-style-transfer-and-illustrative-rendering.md) and differs from [Illustrative Transparency](5351-illustrative-transparency.md) by using explicit style transfer textures and curvature-based contour masking [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `EntryPoint` (vec3), `ExitPointCoord` (vec4), `lightPos` (vec3) as attributes; `NormalMatrix` (mat4), `VolumeTex` (sampler3D), `ExitPoints` (sampler2D), `StepSize` (float), `Threshold` (float), `ScreenSize` (vec2), `transferFunctionTexture` (sampler1D), `indexFunctionTexture` (sampler1D), `styleTransferTexture` (sampler2DArray) as uniforms [S1, unofficial].
*   **Outputs:** `FragColor` (vec4) [S1, unofficial].

**Data Structures:**
*   **ExitPoints Texture:** A 2D texture where each texel at normalized fragment coordinates stores the 3D world-space exit point of the ray through the volume [S1, unofficial].
*   **Style Transfer Texture:** A 2D array texture with `AVAILABLE_STYLE_COUNT` layers, each containing a 2D style map [S1, unofficial].
*   **Transfer Function Texture:** A 1D texture where the Red channel stores a material index and the Green channel stores opacity [S1, unofficial].

**Parameters:**
*   `StepSize`: Distance between samples along the ray. Default: $0.01$ [S1, unofficial].
*   `Threshold`: Minimum density value to process. Default: $0.15$ [S1, unofficial].
*   `AVAILABLE_STYLE_COUNT`: Number of layers in the style transfer texture. Value: $34$ [S1, unofficial].
*   `USE_NOISE_JITTER`: Boolean flag to enable jittering of the ray start position [S1, unofficial].
*   `USE_THRESHOLD`: Boolean flag to enable density thresholding [S1, unofficial].
*   `USE_CONTOUR`: Boolean flag to enable contour line rendering [S1, unofficial].

**Algorithm:**
1.  **Ray Initialization:**
    *   Retrieve the exit point $\mathbf{p}_{exit}$ from the `ExitPoints` texture using normalized fragment coordinates: $\mathbf{p}_{exit} = \text{ExitPoints}(\frac{\mathbf{c}_{frag}.st}{\mathbf{w}_{screen}})$ [S1, unofficial].
    *   If $\mathbf{p}_{exit}$ equals the entry point $\mathbf{p}_{entry}$, discard the fragment [S1, unofficial].
    *   Compute ray direction $\mathbf{d} = \mathbf{p}_{exit} - \mathbf{p}_{entry}$ and length $L = \|\mathbf{d}\|$ [S1, unofficial].
    *   Compute step vector $\mathbf{s} = \text{StepSize} \cdot \frac{\mathbf{d}}{L}$ [S1, unofficial].
    *   Initialize ray position $\mathbf{p} = \mathbf{p}_{entry}$ [S1, unofficial]. If `USE_NOISE_JITTER` is active, jitter $\mathbf{p}$ using simplex noise: $\mathbf{p} \leftarrow \mathbf{p} + \mathbf{s} \cdot \text{snoise}(\frac{\mathbf{c}_{frag}.xy}{2.5})$ [S1, unofficial].
    *   Initialize accumulators: destination color $\mathbf{c}_{dst} = (0,0,0,0)$, current normal $\mathbf{n} = (1,0,0)$, base style color $\mathbf{c}_{base} = (0,0,0,0)$, and source color $\mathbf{c}_{src} = (0,0,0,0)$ [S1, unofficial].

2.  **Ray Marching Loop:**
    While $\mathbf{c}_{dst}.a < 1.0$ and $L > 0$:
    *   **Sample Density:** $\rho = \text{VolumeTex}(\mathbf{p}).x$ [S1, unofficial].
    *   **Threshold Check:** If `USE_THRESHOLD` is active and $\rho \le \text{Threshold}$, skip to step 2.10 [S1, unofficial].
    *   **Transfer Function Lookup:**
        *   Sample opacity $\alpha = \text{transferFunctionTexture}(\rho).g$ [S1, unofficial].
        *   Sample material index $I = \text{transferFunctionTexture}(\rho).r$ [S1, unofficial].
    *   **Style Index Calculation:**
        *   Sample style index from index function: $idx_{style} = \lfloor \text{indexFunctionTexture}(I).r \cdot \text{AVAILABLE\_STYLE\_COUNT} \rfloor$ [S1, unofficial].
    *   **Normal Estimation:**
        *   Compute gradient $\mathbf{g}$ at $\mathbf{p}$ using forward differences with step size `StepSize` $h$:
            $$ \mathbf{g} = \begin{bmatrix} \text{VolumeTex}(\mathbf{p} + (h,0,0)).x - \rho \\ \text{VolumeTex}(\mathbf{p} + (0,h,0)).x - \rho \\ \text{VolumeTex}(\mathbf{p} + (0,0,h)).x - \rho \end{bmatrix} $$
            [S1, unofficial].
        *   Transform gradient to world space: $\mathbf{n}_{new} = \text{NormalMatrix} \cdot \mathbf{g}$ [S1, unofficial].
        *   Store previous normal: $\mathbf{n}_{prev} = \mathbf{n}$ [S1, unofficial].
        *   Update normal: $\mathbf{n} = \mathbf{n}_{new}$ [S1, unofficial].
    *   **Style Transfer:**
        *   Map normal to 2D coordinates using the litsphere projection: $\mathbf{u} = (\frac{n_x + 1}{2}, \frac{-n_y + 1}{2})$ [S1, unofficial].
        *   Sample style color: $\mathbf{c}_{base} = \text{styleTransferTexture}(\mathbf{u}, idx_{style})$ [S1, unofficial].
    *   **Contour Line Application (Optional):**
        *   If `USE_CONTOUR` is active:
            *   Calculate curvature approximation $\kappa$:
                $$ \kappa = \arccos\left(\frac{\mathbf{n} \cdot \mathbf{n}_{prev}}{\|\mathbf{n}\| \|\mathbf{n}_{prev}\|}\right) \cdot \text{StepSize} $$
                [S1, unofficial].
            *   Calculate contour thickness factor $T_{kv} = \text{thickness} \cdot \kappa$ (where `thickness` is $1.0$) [S1, unofficial].
            *   Calculate contour condition $C = \sqrt{T_{kv}(2 - T_{kv})}$ [S1, unofficial].
            *   Calculate view dot product $N \cdot V = |\mathbf{n} \cdot \frac{-\mathbf{p}}{\|\mathbf{p}\|}|$ [S1, unofficial].
            *   If $N \cdot V \le C$:
                *   Calculate lighting delta $\Delta = 1 - \min(1, \frac{C - N \cdot V}{C})$ [S1, unofficial].
                *   Calculate adjusted length $L_{adj} = \min(1, \frac{\|\mathbf{n}\|}{\Delta})$ [S1, unofficial].
                *   Sample matcap style using position and normal: $\mathbf{c}_{base} = \text{styleTransferTexture}(\text{matcap}(\mathbf{p}, \mathbf{n}), idx_{style})$ [S1, unofficial].
    *   **Compositing:**
        *   Set source color: $\mathbf{c}_{src} = (\mathbf{c}_{base}.rgb, \alpha)$ [S1, unofficial].
        *   Pre-multiply alpha: $\mathbf{c}_{src}.rgb \leftarrow \mathbf{c}_{src}.rgb \cdot \mathbf{c}_{src}.a$ [S1, unofficial].
        *   Composite into destination: $\mathbf{c}_{dst} = (1 - \mathbf{c}_{dst}.a)\mathbf{c}_{src} + \mathbf{c}_{dst}$ [S1, unofficial].
    *   **Advance:**
        *   $\mathbf{p} \leftarrow \mathbf{p} + \mathbf{s}$ [S1, unofficial].
        *   $L \leftarrow L - \text{StepSize}$ [S1, unofficial].

3.  **Output:**
    *   Set `FragColor` = $\mathbf{c}_{dst}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import Tuple, List

def raycast_with_style_transfer_and_contours(
    entry_point: Tuple[float, float, float],
    exit_points: List,  # Texture2D
    volume_tex: List,   # Texture3D
    transfer_func: List, # Texture1D
    index_func: List,   # Texture1D
    style_tex: List,    # Texture2DArray
    normal_matrix: List, # mat4
    screen_size: Tuple[float, float],
    frag_coord: Tuple[float, float],
    step_size: float = 0.01,
    threshold: float = 0.15,
    available_style_count: int = 34,
    use_noise_jitter: bool = False,
    use_threshold: bool = False,
    use_contour: bool = False
) -> Tuple[float, float, float, float]:
    # 1. Ray Initialization
    exit_point = exit_points.sample(frag_coord[0] / screen_size[0], frag_coord[1] / screen_size[1]).xyz
    if entry_point == exit_point:
        return (0.0, 0.0, 0.0, 0.0)

    ray_direction = [exit_point[i] - entry_point[i] for i in range(3)]
    ray_length = math.sqrt(sum(v**2 for v in ray_direction))
    if ray_length < 1e-6:
        return (0.0, 0.0, 0.0, 0.0)
        
    step_vector = [step_size * ray_direction[i] / ray_length for i in range(3)]

    pos = list(entry_point)
    if use_noise_jitter:
        pos = [pos[i] + step_vector[i] * snoise_2d(frag_coord[0] / 2.5, frag_coord[1] / 2.5) for i in range(3)]

    dst = [0.0, 0.0, 0.0, 0.0]
    normal = [1.0, 0.0, 0.0]
    base_color = [0.0, 0.0, 0.0, 0.0]
    src = [0.0, 0.0, 0.0, 0.0]

    # 2. Ray Marching Loop
    while dst[3] < 1.0 and ray_length > 0.0:
        density = volume_tex.sample(pos).x

        if use_threshold and density <= threshold:
            pos = [pos[i] + step_vector[i] for i in range(3)]
            ray_length -= step_size
            continue

        tf_sample = transfer_func.sample(density)
        opacity = tf_sample.g
        index_val = tf_sample.r

        idx_sample = index_func.sample(index_val)
        style_index = int(idx_sample.x * available_style_count)

        h = step_size
        look_up = density
        grad_x = volume_tex.sample([pos[0] + h, pos[1], pos[2]]).x - look_up
        grad_y = volume_tex.sample([pos[0], pos[1] + h, pos[2]]).x - look_up
        grad_z = volume_tex.sample([pos[0], pos[1], pos[2] + h]).x - look_up
        gradient = [grad_x, grad_y, grad_z]

        previous_normal = list(normal)
        normal = mat4_mul_vec3(normal_matrix, gradient + [0.0])

        litsphere_u = [normal[0] * 0.5 + 0.5, -normal[1] * 0.5 + 0.5]
        base_color = style_tex.sample(litsphere_u + [float(style_index)])

        if use_contour:
            magnitudes = math.sqrt(sum(v**2 for v in normal)) * math.sqrt(sum(v**2 for v in previous_normal))
            if magnitudes > 1e-6:
                curvature = math.acos(sum(n * p for n, p in zip(normal, previous_normal)) / magnitudes) * step_size
            else:
                curvature = 0.0

            thickness = 1.0
            Tkv = thickness * curvature
            cond = math.sqrt(max(0.0, Tkv * (2.0 - Tkv)))

            view_dir = [-pos[i] / math.sqrt(sum(v**2 for v in pos)) for i in range(3)]
            n_dot_v = abs(sum(n * v for n, v in zip(normal, view_dir)))

            if n_dot_v <= cond and cond > 1e-6:
                lit_delta = 1.0 - min(1.0, (cond - n_dot_v) / cond)
                adjusted_length = min(1.0, math.sqrt(sum(v**2 for v in normal)) / lit_delta)
                matcap_uv = matcap_uv_calc(pos, normal)
                base_color = style_tex.sample(matcap_uv + [float(style_index)])

        src = [base_color[0], base_color[1], base_color[2], opacity]
        src[0] *= src[3]
        src[1] *= src[3]
        src[2] *= src[3]
        dst = [(1.0 - dst[3]) * src[i] + dst[i] for i in range(3)] + [dst[3]]

        pos = [pos[i] + step_vector[i] for i in range(3)]
        ray_length -= step_size

    return tuple(dst)

def snoise_2d(x: float, y: float) -> float:
    # Simplex noise implementation omitted [G]
    return 0.0

def matcap_uv_calc(position: Tuple[float, float, float], normal: Tuple[float, float, float]) -> Tuple[float, float]:
    # Stereographic projection of view vector onto normal plane [G]
    view = [-position[i] / math.sqrt(sum(v**2 for v in position)) for i in range(3)]
    tangent = normalize(cross(normal, [0.0, 1.0, 0.0]))
    bitangent = cross(normal, tangent)
    uv = [dot(view, tangent), dot(view, bitangent)]
    return (uv[0] * 0.5 + 0.5, uv[1] * 0.5 + 0.5)

def normalize(v: List[float]) -> List[float]:
    l = math.sqrt(sum(x**2 for x in v))
    return [x / l for x in v] if l > 0 else v

def cross(a: List[float], b: List[float]) -> List[float]:
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

def mat4_mul_vec3(m: List, v: List[float]) -> List[float]:
    # Standard 4x4 matrix-vector multiplication [G]
    return [
        m[0]*v[0] + m[1]*v[1] + m[2]*v[2] + m[3],
        m[4]*v[0] + m[5]*v[1] + m[6]*v[2] + m[7],
        m[8]*v[0] + m[9]*v[1] + m[10]*v[2] + m[11]
    ]
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Performance:** The method requires multiple texture lookups per sample (volume, transfer function, index function, style array) and gradient computation (3 additional volume samples) [S1, unofficial].
*   **Strengths:** Not given in the sources. [S1, unofficial]
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources. [S1, unofficial]
*   **When not to use:** Not given in the sources. [S1, unofficial]

## Background
The method originates from the "FGC_T3" implementation in the repository `jose-villegas/IllustrativeVolumeRendering` [S1, unofficial].

## Sources
[S1] jose-villegas/IllustrativeVolumeRendering, https://github.com/jose-villegas/IllustrativeVolumeRendering, fetched 2026-10-26 (unofficial)
