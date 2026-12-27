# MacCormack Advection Scheme

Also called: MacCormack routine

## Overview
The MacCormack advection scheme is a higher-order numerical method used to advect scalar fields (such as smoke density or temperature) and vector fields (velocity) in fluid simulations [S1, unofficial]. It solves the problem of excessive numerical smoothing inherent in standard first-order semi-Lagrangian advection, which causes low-resolution grids to lose visual detail and appear overly viscous [S1, unofficial]. By combining a forward semi-Lagrangian step with a backward correction step, it achieves second-order accuracy, providing significantly sharper details on coarse grids compared to standard semi-Lagrangian methods [S1, unofficial][S2].

## How it works
The method computes the advected quantity $\phi^{n+1}$ at time step $n+1$ from the quantity $\phi^n$ at time step $n$, using a velocity field $\mathbf{u}$ and a time step $\Delta t$ [S1, unofficial][S2].

### Inputs and Outputs
*   **Input:** Current field $\phi^n$ (scalar or vector), velocity field $\mathbf{u}$, time step $\Delta t$ [S1, unofficial][S2].
*   **Output:** Advected field $\phi^{n+1}$ [S1, unofficial][S2].

### Data Structures
*   **Grid:** A 3D regular grid of resolution $W \times H \times D$ [S1, unofficial].
*   **Textures:** The fields $\phi^n$ and $\mathbf{u}$ are stored in 3D textures [S1, unofficial].
*   **Sampling:** `samLinear` performs trilinear interpolation for the final advection step, while `samPointClamp` performs point sampling with boundary clamping to avoid interpolation artifacts during limiter calculation [S1, unofficial].

### Formulas
The core update consists of three stages [S1, unofficial][S2]:

1.  **Forward Semi-Lagrangian Step:**
    $$ \hat{\phi}^{n+1} = \mathcal{A}(\phi^n) $$
    Where $\mathcal{A}$ advects $\phi^n$ forward using the velocity $\mathbf{u}$ [S1, unofficial].

2.  **Backward Semi-Lagrangian Step:**
    $$ \hat{\phi}^n = \mathcal{A}^R(\hat{\phi}^{n+1}) $$
    Where $\mathcal{A}^R$ advects the intermediate result $\hat{\phi}^{n+1}$ backward using the reversed velocity $-\mathbf{u}$ [S1, unofficial].

3.  **Correction (MacCormack Update):**
    $$ \phi^{n+1} = \hat{\phi}^{n+1} + \frac{1}{2}(\phi^n - \hat{\phi}^n) $$

### Algorithm Steps
The implementation processes each cell in parallel [G]. For a given output cell with index `in.cell_index`:

1.  **Retrieve Velocity:** Sample the velocity at the center of the current cell using point clamping [S1, unofficial].
2.  **Trace Backward Characteristic:** Calculate the position from which the particle originated in the forward step [S1, unofficial].
3.  **Determine Sample Corner:** Find the cell corner closest to the traced position to identify the 8 surrounding nodes used for interpolation in the forward step [S1, unofficial].
4.  **Compute Half-Texel Offsets:** Calculate the offset to the centers of the 8 neighboring texels relative to the cell corner [S1, unofficial].
5.  **Sample Neighbors for Limiter:** Sample the original field $\phi^n$ at the 8 nodes surrounding the traced position using point clamping [S1, unofficial].
6.  **Perform Forward Advection ($\hat{\phi}^{n+1}$):** Sample $\phi^n$ at the traced position using linear interpolation [S1, unofficial].
7.  **Perform Backward Advection ($\hat{\phi}^n$):** Sample the intermediate field $\hat{\phi}^{n+1}$ at the current cell center using point clamping [S1, unofficial].
8.  **Combine and Clamp:** Compute the final value and clamp it to the range determined by the 8 neighbors to ensure stability [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cell_index_to_texcoord(idx, width, height, depth):
    return (idx[0] / width, idx[1] / height, (idx[2] + 0.5) / depth)

def sample_point_clamp(texture, coord):
    return texture[coord]

def sample_linear(texture, coord):
    return texture[coord]

def maccormack_advection(cell_index, timestep, velocity_tex, phi_n_tex, phi_n_1_hat_tex, width, height, depth):
    # 1. Retrieve velocity at cell center
    cell_velocity = sample_point_clamp(velocity_tex, cell_index)

    # 2. Trace back along initial characteristic
    traced_pos = (cell_index[0] - timestep * cell_velocity[0],
                  cell_index[1] - timestep * cell_velocity[1],
                  cell_index[2] - timestep * cell_velocity[2])

    # 3. Find cell corner closest to particle for limiter support
    corner_idx = (math.floor(traced_pos[0] + 0.5),
                  math.floor(traced_pos[1] + 0.5),
                  math.floor(traced_pos[2] + 0.5))
    corner_tc = cell_index_to_texcoord(corner_idx, width, height, depth)

    # 4. Compute half-texel offsets to texel centers
    ht = (0.5 / width, 0.5 / height, 0.5 / depth)

    # 5. Sample 8 surrounding nodes for limiter range
    offsets = [
        (-ht[0], -ht[1], -ht[2]), (-ht[0], -ht[1], ht[2]),
        (-ht[0], ht[1], -ht[2]),  (-ht[0], ht[1], ht[2]),
        (ht[0], -ht[1], -ht[2]),  (ht[0], -ht[1], ht[2]),
        (ht[0], ht[1], -ht[2]),   (ht[0], ht[1], ht[2])
    ]
    node_values = [sample_point_clamp(phi_n_tex, (corner_tc[0]+o[0], corner_tc[1]+o[1], corner_tc[2]+o[2])) for o in offsets]
    phi_min = min(node_values)
    phi_max = max(node_values)

    # 6. Perform forward advection step (intermediate)
    traced_tc = cell_index_to_texcoord(corner_idx, width, height, depth)
    phi_n_1_hat_val = sample_linear(phi_n_tex, traced_tc)

    # 7. Perform backward advection step (intermediate)
    phi_n_hat_val = sample_point_clamp(phi_n_1_hat_tex, cell_index)

    # 8. Combine and clamp
    original_val = sample_point_clamp(phi_n_tex, cell_index)
    r = phi_n_1_hat_val + 0.5 * (original_val - phi_n_hat_val)
    r = max(min(r, phi_max), phi_min)
    return r
```

### Parameters
*   **Time Step ($\Delta t$):** Must satisfy the CFL condition for stability, as the scheme is not unconditionally stable [S1, unofficial].

### Edge Cases and Pitfalls
*   **Stability:** The MacCormack scheme is not unconditionally stable, requiring the limiter to prevent numerical blow-up [S1, unofficial].
*   **Boundary Conditions:** Point clamping is used to handle boundaries when sampling neighbors for the limiter, ensuring that out-of-bounds accesses do not introduce artifacts [S1, unofficial].
*   **Negative Density:** In variants without clamping, the correction term can produce negative densities, especially near open boundaries with inflow [S2].

## Subtopics

### MacCormack Advection with Clamping
A variant of the MacCormack scheme designed to prevent negative density and unstable inflow behavior [S2]. Instead of the standard linear correction, it reverts to the forward Semi-Lagrangian result if the corrected value would exceed the bounds of the initial interpolation [S2].

*   **Definition:** A second-order transport scheme based on Semi-Lagrangian advection (ASL) that preserves small-scale content while preventing physical violations [S2].
*   **Formula:**
    1.  Forward step: $\hat{s}_{t+1} = A_{SL}(s_t, u_t)$ [S2]
    2.  Backward step: $\hat{s}_{t} = A_{SL}(\hat{s}_{t+1}, -u_t)$ [S2]
    3.  Standard Correction: $s^{t+1} = \hat{s}_{t+1} + 0.5(s_t - \hat{s}_{t})$ [S2]
    4.  **Clamped Variant:**
        $$ s^{t+1} = \begin{cases} \hat{s}_{t+1} & \text{if } \hat{s}_{t+1} \leq \hat{s}^{max}_{t+1} \\ \min(s_t, \hat{s}_{t+1}) & \text{otherwise} \end{cases} $$
        Where $\hat{s}^{max}_{t+1}$ is the maximum value used for interpolation in the first ASL step [S2].
*   **When to choose:** Use this variant when simulating quantities like density that must remain non-negative, particularly in scenarios with open boundaries or explicit inflow, where standard MacCormack correction causes negative density and escalating inflow artifacts [S2].
*   **Comparison:** The clamped result is smoother than the unclamped MacCormack result but retains more detail than standard ASL [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** On GPUs, higher-order schemes are often more efficient than increasing grid resolution to achieve visual quality, because arithmetic operations are cheaper than memory bandwidth [S1, unofficial].
*   **Accuracy:** MacCormack advection on a 128×64×64 grid produces comparable visual detail to Semi-Lagrangian advection on a 256×128×128 grid [S1, unofficial].
*   **Stability:** Not unconditionally stable. Requires a limiter and a sufficiently small time step to prevent numerical blow-up [S1, unofficial].

## Background
The MacCormack scheme was originally developed for computational fluid dynamics and adapted for real-time GPU fluid simulation [S1, unofficial]. In the context of real-time graphics, it was popularized by Selle et al. (2007) for use in GPU-based Navier-Stokes solvers to improve the visual fidelity of smoke and water simulations on low-resolution grids [S1, unofficial]. It is widely used in real-time fluid rendering frameworks where performance constraints prevent the use of high-resolution grids [S1, unofficial].

## Sources
[S1] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
