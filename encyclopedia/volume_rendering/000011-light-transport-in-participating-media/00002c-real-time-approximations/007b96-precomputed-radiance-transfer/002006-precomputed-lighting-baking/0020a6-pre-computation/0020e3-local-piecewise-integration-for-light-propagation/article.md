# Local Piecewise Integration for Light Propagation

Also called: Local Piecewise Integration

## Overview
Local Piecewise Integration is a real-time approximation method for light transport in participating media that computes high-resolution local shadows and global illumination interactively [S3]. It solves the computational bottleneck of volumetric illumination by approximating absorption integrals using discrete local segments and solving a grid-based convection-diffusion equation for light propagation [S3]. It is distinguished from full path-tracing methods by its reliance on iterative grid-based simulation rather than stochastic sampling, and from simple direct illumination by its inclusion of first-order inscattering approximations via a diffusion step [S1, S3].

## How it works
The method computes high-resolution local shadows by integrating opacity along short ray segments originating from each voxel towards the light source, forming the basis for global shadow calculation [S3]. It operates by splitting the light transport equation into a convection step (absorption) and a diffusion step (scattering) [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Volume dataset (density/extinction field) [S1, S3].
    *   Transfer Function (TF) mapping density to opacity $\alpha$ [S1, S3].
    *   Light source parameters (position, direction, intensity $I_0$, color $L_k$) [S1, S3].
    *   Optical properties: absorption coefficient $\sigma_a(x)$, scattering coefficient $\sigma_s$ [S1, S3].
*   **Outputs:**
    *   Light Volume: A 3D texture storing precomputed light segment integrals (energy density $\rho$ or illumination $L$) [S2].
    *   Final Image: Rendered via volume ray casting using the Light Volume [S1].

### Data Structures
1.  **Opacity Volume:** A 3D grid derived from the transfer function and resampled data volume [S1]. It stores $\sigma_a(x)$ for each voxel. Resolution is typically half that of the original volume data to balance performance and quality [S1].
2.  **Light Volume:** A 3D grid of energy density values $\rho_{i,j,k}$ or RGB vectors [S1].
    *   For directional lights, it stores the integral of the scattering coefficient along the straight line from the voxel to the light source [S2].
    *   For the combined field, it stores $L(x)$, the final illumination [S1].
    *   Format: `GL_LUMINANCE` for single-channel intensity or RGB for color fields [S2, S1].
3.  **Shadow Volume Representation (SVR):** A multi-resolution data structure storing global opacity segments $\alpha_g$ to manage large-scale volumes [S3].

### Parameters
*   $\Delta x$: Grid resolution for light simulation. Can be lower than the volume dataset resolution [S1].
*   $\Delta s$: Step length for global light integration, equal to the length of local piecewise segments. Typical value: 8–16 voxels [S3].
*   $N$: Number of samples taken along a local piecewise segment [S3].
*   $\sigma_s$: Scattering coefficient. Scalar for monochrome, vector $\hat{\sigma}_s$ (three coefficients) for color channels in diffusion step [S1].
*   $I_{bias}$: Minimum lighting adjustment to prevent completely dark regions [S3].
*   $R_\Omega$: Scattering sphere radius; controls shadow distinctness [S3].
*   CFL Condition: $C = c\Delta t / \Delta x \le 1$ [S1]. Implementation uses $c\Delta t = \Delta x / 2$, so $C = 1/2$ [S1].
*   Iterations per layer: Typically 4–5 iterations for the upwind scheme to reach steady state [S1].

### Formulas
1.  **Local Segment Transparency:**
    The transparency of a single segment starting at $s_n$ is:
    $$ T_{lp}(s_n) = e^{-\int_{s_n}^{s_n+\Delta s} \tau(t) dt} $$
    where $\tau(t)$ is the absorption coefficient [S3].

2.  **Discretized Segment Opacity:**
    The opacity $\alpha_{lp}(s_n)$ of a segment is computed by sampling $N$ points $n_i$ along the segment:
    $$ \alpha_{lp}(s_n) = 1 - \prod_{i=0}^{N} (1 - \alpha(n_i)) $$
    where $\alpha(n_i)$ is the opacity of the $i$-th sample point in the TF domain [S3].

3.  **Direct Light Intensity:**
    The intensity reaching position $s$ is:
    $$ I(s) = I_0 \times \prod_{n=0}^{k} T_{lp}(s_n) $$
    where $s_n = n\Delta s$ and $s_0$ is the current voxel location [S3].

4.  **Convection Equation (Absorption):**
    $$ \frac{\partial \rho(x)}{\partial t} = -c \mathbf{u}(x) \cdot \nabla \rho(x) - \sigma_a(x)\rho(x) $$
    where $c$ is speed of light, $\mathbf{u}(x)$ is unit light direction, $\sigma_a(x)$ is absorption coefficient [S1].

5.  **Diffusion Equation (Scattering):**
    $$ \frac{\partial \rho(x)}{\partial t} = \sigma_s \nabla^2 \rho(x) $$
    For color, $\sigma_s$ becomes a vector $\hat{\sigma}_s$ [S1].

6.  **Upwind Gradient (x-component):**
    $$ \rho_{i,j,k}^x = \begin{cases} \frac{\rho_{i+1,j,k} - \rho_{i,j,k}}{\Delta x} & \text{if } u_{i,j,k} < 0 \\ \frac{\rho_{i,j,k} - \rho_{i-1,j,k}}{\Delta x} & \text{if } u_{i,j,k} > 0 \end{cases} $$
    Similar definitions apply for y and z components [S1].

7.  **Light Field Composition:**
    $$ L(x) = \sum_{k=1}^{N} (\rho_k(x) L_k) $$
    where $\rho_k$ is the energy density for light source $k$ and $L_k$ is its color [S1].

8.  **Final Rendering:**
    $$ L_{final}(x) = L(x) (I_a(x) + I_d(x) + I_s(x)) $$
    where $I_a, I_d, I_s$ are ambient, diffuse, and specular lighting components [S1].

### Algorithm Steps

1.  **Initialize Opacity Volume:**
    *   Compute $\sigma_a(x)$ from the Transfer Function and volume data [S1].
    *   If TF or volume data changes, update this volume [S1].

2.  **Compute Local Piecewise Segments:**
    *   For each voxel location in the volume, cast rays in the direction of the light source [S3].
    *   Compute transparency $T_{lp}(s_n)$ for segments starting at $s_n = n\Delta s$ [S3].
    *   Store these segments. They must be recomputed if the TF changes or the volume moves relative to the light source [S3].

3.  **Initialize Light Volume:**
    *   Set boundary values according to light source type:
        *   **Distant Light:** Hybrid Dirichlet-Neumann condition. Dirichlet where surface normal faces light ($\rho|_{\partial \Omega} = \rho_D$), Neumann otherwise ($\frac{\partial \rho}{\partial n} = 0$) [S1].
        *   **Internal Point Light:** Set voxels within distance $2\Delta x$ from light position $x_P$ to intensity $\rho_P$. Treat as internal boundary [S1].
    *   Set interior values to zero (except for internal point lights) [S1].

4.  **Solve Convection (Absorption):**
    *   For each light source, solve the convection equation using a first-order upwind scheme [S1].
    *   Update layer by layer along the light propagation direction [S1].
    *   Repeat until steady state ($-c \mathbf{u} \cdot \nabla \rho - \sigma_a \rho = 0$) is reached, typically 4–5 iterations per layer [S1].
    *   Accumulate results into a single energy volume [S1].

5.  **Compose Light Field:**
    *   Combine solutions from all light sources into a single light color field $L(x)$ using Eq. 22 [S1].

6.  **Solve Diffusion (Scattering):**
    *   Solve the diffusion equation for scattering using Gauss-Seidel iteration on the combined light field $L(x)$ [S1].
    *   Use the solution at $t=1$ as the final illumination volume [S1].

7.  **Render:**
    *   Perform volume ray casting.
    *   For each sample point, lookup illumination $L(x)$ from the final volume [S1].
    *   Combine with Phong shading [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_light_volume(volume_data, transfer_function, lights, grid_shape, delta_x):
    # 1. Initialize Opacity Volume
    # Compute sigma_a(x) from the Transfer Function and volume data [S1]
    opacity_volume = [transfer_function(volume_data[i, j, k]) for i in range(grid_shape[0]) for j in range(grid_shape[1]) for k in range(grid_shape[2])]
    
    # 2. Compute Local Piecewise Segments (Shadow Volume Representation)
    # For each voxel location in the volume, cast rays in the direction of the light source [S3]
    svr = []
    for light in lights:
        segments = []
        for i in range(grid_shape[0]):
            for j in range(grid_shape[1]):
                for k in range(grid_shape[2]):
                    T_lp = 1.0
                    # Compute transparency T_lp(s_n) for segments starting at s_n = n*delta_s [S3]
                    for n in range(10): # Number of segments
                        alpha_seg = 0.0
                        for m in range(8): # N samples per segment
                            # TODO: Sample along ray to compute opacity alpha(n_i) [S3]
                            alpha_seg = 1.0 - (1.0 - alpha_seg) * (1.0 - transfer_function(volume_data[0]))
                        T_lp *= (1.0 - alpha_seg)
                    segments.append(T_lp)
        svr.append(segments)
        
    # 3. Initialize Light Volume
    light_volume = [0.0] * (grid_shape[0] * grid_shape[1] * grid_shape[2])
    
    # 4. Solve Convection for each light source
    for light in lights:
        rho = [0.0] * len(light_volume)
        # TODO: Apply hybrid Dirichlet-Neumann boundary conditions based on light direction and surface normals [S1]
        
        # Update layer by layer along the light propagation direction [S1]
        # TODO: Iterate through layers ordered by light propagation direction [S1]
        for _ in range(5): # 4-5 iterations per layer [S1]
            rho = upwind_step(rho, opacity_volume, light.direction, delta_x, grid_shape)
        # Accumulate results into a single energy volume [S1]
        light_volume = [light_volume[i] + rho[i] * light.color for i in range(len(light_volume))]

    # 5. Solve Diffusion
    # Solve diffusion equation for scattering using Gauss-Seidel iteration on combined light field L(x) [S1]
    final_illumination = solve_diffusion_gauss_seidel(light_volume, grid_shape, delta_x)
    return final_illumination

def upwind_step(rho, opacity_volume, light_direction, delta_x, grid_shape):
    new_rho = [0.0] * len(rho)
    c_dt = delta_x / 2.0 # CFL condition C = 1/2 [S1]
    for idx in range(len(rho)):
        i, j, k = idx // (grid_shape[1]*grid_shape[2]), (idx // grid_shape[2]) % grid_shape[1], idx % grid_shape[2]
        u, v, w = light_direction
        # Upwind gradient components [S1]
        grad_x = (rho[idx + grid_shape[1]*grid_shape[2]] - rho[idx]) / delta_x if u < 0 else (rho[idx - grid_shape[1]*grid_shape[2]] - rho[idx]) / delta_x
        grad_y = (rho[idx + grid_shape[2]] - rho[idx]) / delta_x if v < 0 else (rho[idx - grid_shape[2]] - rho[idx]) / delta_x
        grad_z = (rho[idx + 1] - rho[idx]) / delta_x if w < 0 else (rho[idx - 1] - rho[idx]) / delta_x
        convection = -c_dt * (u * grad_x + v * grad_y + w * grad_z)
        sigma_a = opacity_volume[idx]
        new_rho[idx] = (1.0 - sigma_a) * rho[idx] + convection
    return new_rho

def solve_diffusion_gauss_seidel(light_volume, grid_shape, delta_x):
    new_L = light_volume[:]
    sigma_s = 1.0
    for idx in range(len(light_volume)):
        # Gauss-Seidel iteration for diffusion equation [S1]
        laplacian = 0.0
        laplacian += light_volume[idx + grid_shape[1]*grid_shape[2]] - light_volume[idx]
        laplacian += light_volume[idx - grid_shape[1]*grid_shape[2]] - light_volume[idx]
        laplacian += light_volume[idx + grid_shape[2]] - light_volume[idx]
        laplacian += light_volume[idx - grid_shape[2]] - light_volume[idx]
        laplacian += light_volume[idx + 1] - light_volume[idx]
        laplacian += light_volume[idx - 1] - light_volume[idx]
        new_L[idx] = light_volume[idx] + sigma_s * laplacian / (delta_x**2)
    return new_L

def render_frame(volume_data, transfer_function, light_volume, grid_shape):
    # Volume ray casting [S1]
    # For each sample point, lookup illumination L(x) from the final volume [S1]
    # Combine with Phong shading: L_final(x) = L(x)(Ia(x) + Id(x) + Is(x)) [S1]
    pass
```

### Edge Cases and Pitfalls
*   **Numerical Dissipation:** The first-order upwind scheme causes soft shadows instead of hard shadows due to numerical dissipation [S1]. This is generally acceptable for visual plausibility but limits shadow sharpness [S1].
*   **Block Artifacts:** If the Shadow Volume Representation (SVR) resolution is too low, block artifacts (jagged edges) appear on sharp surfaces [S3].
*   **Banding Effects:** Interpolation between shadowed and un-shadowed regions can cause banding effects, especially when SVR size is reduced [S3].
*   **Optically Thick Assumption:** The model assumes the volume is optically thick [S1]. Results remain plausible even if this is not strictly met, but accuracy degrades for very transparent media [S1].
*   **Memory Constraints:** The entire volume data and light volumes are stored in GPU memory, constraining maximum volume size by available VRAM [S1].
*   **Dynamic Updates:** Local piecewise segments must be recomputed whenever the Transfer Function changes or the volume moves relative to the light source [S3].

## Subtopics

### [Piecewise Integration](10689-piecewise-integration.md)
Piecewise Integration is a precomputation technique for real-time volume rendering that approximates global light transport by dividing light paths into discrete segments. It solves the problem of expensive volumetric illumination by storing transmittance data in a multiresolution 3D texture, allowing incoming radiance to be computed via a single texture lookup per sample. It is distinguished from full path-tracing methods by its reliance on precomputed segment data and from simple direct illumination by its inclusion of first-order inscattering approximations.

### [Shadow Volume Propagation](14262-shadow-volume-propagation.md)
Shadow volume propagation is an illumination model for volume rendering that approximates light propagation direction to generate shadows and simulate scattering within volumetric datasets. It decouples shadow computation from scattering to achieve hard shadow borders, which improves depth perception. Unlike half-angle slicing, it specifically separates chromaticity and luminance processing.

## Operating characteristics
*   **Time Complexity:** Integration of light intensities without local piecewise approximation is approximately 10 times slower [S3]. The method allows for incremental updates, maintaining high frame rates (15–22 fps) once light calculations are updated, as only one additional texture lookup is needed per sample [S3].
*   **Memory Complexity:** Requires storing the opacity volume, light volume, and SVR in GPU memory [S1]. The light volume resolution is typically half the original volume data resolution [S1].
*   **Measured Performance:** On a laptop with Intel 1.7GHz CPU and NVIDIA Geforce 460M GPU, light simulation for a 128×128×128 volume takes 34ms for absorption and 18ms for scattering [S1]. Global light integration updates in 284–552 ms (for 8 voxel segments) depending on SVR size [S3].
*   **Accuracy:** Root Mean Square (RMS) error of 0.19 for $\Delta E$ (CIE 1976 L*u*v* color space), with 6% of pixels having $\Delta E$ above 6 [S3].
*   **Strengths:** Interactive performance; handles light sources anywhere in the scene (even within the volume); supports large-scale volumes via multi-resolution data management [S3].
*   **Limitations:** Soft shadows due to numerical dissipation; memory constrained by GPU VRAM; requires recomputation for TF or volume changes [S1, S3].
*   **When to Use:** Real-time volume visualization where interactive frame rates are crucial and precomputation is not feasible or dynamic lighting is required [S1].
*   **When Not to Use:** When hard shadows are strictly required or when GPU memory is insufficient for the volume size [S1, S3].

## Background
Local Piecewise Integration was introduced to efficiently compute the propagation of light from a global light source towards each voxel in a volumetric dataset [S3]. It is based on the work of [S3] (2008) and [S1] (2013), which extended grid-based illumination methods for volume visualization. The method uses finite difference methods to solve convection-diffusion equations, building on classical numerical schemes like the upwind method [Courant et al. 1952] [S1]. It is implemented using NVIDIA CUDA for simulation and OpenGL for rendering [S1].

## Sources
[S1] Fast global illumination for interactive volume visualization, https://doi.org/10.1145/2448196.2448205, fetched 2026-10-30
[S2] A lighting model for general participating media, https://doi.org/10.1145/1053427.1053446, fetched 2026-11-02
[S3] Interactive Global Light Propagation in Direct Volume Rendering using Local Piecewise Integration, https://doi.org/10.2312/vg/vg-pbg08/105-112, fetched 2026-10-26
[S4] Flux-Limited Diffusion for Multiple Scattering in Participating Media, https://archive.org/details/arxiv-1403.8105, fetched 2026-10-26
[S5] Principal-Ordinates Propagation for Real-Time Rendering ..., https://cg.ivd.kit.edu/publications/2015/principal-ordinates/ElekCAG2014.pdf, fetched 2026-10-29
