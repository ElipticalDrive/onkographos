# Scattering Tomography Gradient Calculation

Also called: Scattering Tomography

## Overview
Scattering Tomography is an inverse rendering technique used to estimate the spatial distribution of cloud total extinction coefficients $\beta^c(\mathbf{x})$ in scenes containing air molecules and cloud droplets [S1, unofficial]. It solves the problem of reconstructing particle properties from observed images by formulating the estimation as a gradient-based optimization problem [S1, unofficial]. It is distinguished from general differentiable volume rendering by its specific focus on estimating the extinction coefficient of a specific particle type (clouds) while treating air molecule properties as known constants, and by the explicit calculation of the sensitivity term $S_{v,d}$ required for the gradient update [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A discrete grid of scene parameters $\mathcal{M}$ representing the cloud extinction coefficients; a set of light paths $\bar{\mathbf{x}}$ sampled from the camera and light sources; known physical constants for air molecules ($\beta^a(\mathbf{x}), \varpi_a$) and cloud droplets ($\varpi_c$); and phase functions $f_p^a, f_p^c$ [S1, unofficial].
*   **Output:** The gradient of the forward rendering model with respect to the voxel parameters, $\mathcal{G} = \frac{\partial \hat{\mathcal{F}}(\mathcal{M}^t)}{\partial m_v}$, used to update the grid [S1, unofficial].

**Data Structures**
The scene parameters $\mathcal{M}$ are represented as a discrete grid $[\beta_1^c, \beta_2^c, \dots, \beta_{N_u}^c]$ where $N_u$ is the number of voxels [S1, unofficial]. The cloud extinction coefficient is assumed constant within voxel $v$, denoted as $\beta_v^c$ [S1, unofficial]. The domain of voxel $v$ is denoted by $\mathcal{V}_v$ [S1, unofficial].

**Definitions**
*   $\beta^c(\mathbf{x})$: Total extinction coefficient of cloud droplets (unknown, to be estimated) [S1, unofficial].
*   $\beta^a(\mathbf{x})$: Total extinction coefficient of air molecules (known) [S1, unofficial].
*   $\varpi_c$: Single scattering albedo of cloud droplets (known) [S1, unofficial].
*   $\varpi_a$: Single scattering albedo of air molecules (known) [S1, unofficial].
*   $f_p^a(\theta)$: Phase function for air molecules [S1, unofficial].
*   $f_p^c(\theta)$: Phase function for cloud droplets [S1, unofficial].
*   $\overline{\mathbf{x}_b \mathbf{x}_{b+1}}$: The line segment between path vertices $\mathbf{x}_b$ and $\mathbf{x}_{b+1}$ [S1, unofficial].
*   $l_{b,v}$: The length of the intersection of the voxel domain $\mathcal{V}_v$ with the light path segment $\overline{\mathbf{x}_b \mathbf{x}_{b+1}}$ [S1, unofficial].
*   $\theta_{b-1,b}$: The scattering angle at vertex $\mathbf{x}_b$ [S1, unofficial].

**Gradient Calculation Steps**
1.  For each unknown voxel index $v \in [1, \dots, N_u]$ and each detector pixel $d$: [S1, unofficial]
2.  Compute the sensitivity term $S_{v,d}(\bar{\mathbf{x}}|\mathcal{M})$ using the formula below [S1, unofficial].
3.  Accumulate the gradient contribution for the voxel and apply the update rule $m_v^{(t+1)} \leftarrow m_v^{(t)} - \alpha \cdot \sum_{d=1}^{N_d} (I_d^{(t)} - I_d^{\text{gl}}) \mathcal{G}_d$ [S1, unofficial].

**Formula**
The term $S_{v,d}(\bar{\mathbf{x}}|\mathcal{M})$ is calculated as [S1, unofficial]:

$$S_{v,d}(\bar{\mathbf{x}}|\mathcal{M}) = - \sum_{b=0}^B l_{b,v} + \sum_{b=0}^{B-1} \begin{cases} \left( \beta_v^c + \frac{\varpi_a f_p^a(\theta_{b-1,b})}{\varpi_c f_p^c(\theta_{b-1,b})} \beta_v^a \right)^{-1} & \text{if } \mathbf{x}_b \in \mathcal{V}_v \\ 0 & \text{otherwise} \end{cases} \quad (49)$$

Note: The source notation uses a vector inverse format $\begin{pmatrix} \beta_v^c + \dots \\ 0 \end{pmatrix}^{-1}$ [S1, unofficial]. In the context of scalar gradient derivation for extinction, this represents the scalar inverse of the coefficient when the condition is met, or zero otherwise [G]. The term $\beta_v^a$ denotes the air extinction coefficient at voxel $v$ [S1, unofficial].

**Pseudocode**
The following pseudocode implements the gradient calculation and update step for Scattering Tomography, assuming the forward pass has already generated light paths and rendered images [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def scattering_tomography_gradient_update(
    current_extinction_grid: list[float],  # [beta_1^c, ..., beta_Nu^c]
    known_air_extinction: list[float],     # [beta_1^a, ..., beta_Nu^a]
    known_air_albedo: float,               # varpi_a
    known_cloud_albedo: float,             # varpi_c
    phase_function_air: callable,          # f_p^a(theta)
    phase_function_cloud: callable,        # f_p^c(theta)
    light_paths: list[list[tuple[float, float, float]]],  # List of paths, each path is a list of vertices (x, y, z)
    rendered_images: list[float],          # Current rendered pixel values
    ground_truth_images: list[float],      # Target pixel values
    learning_rate: float,                  # alpha
    voxel_origin: tuple[float, float, float],
    voxel_size: float
) -> list[float]:
    """
    Computes the gradient of the cloud extinction coefficients and updates the grid.
    """
    Nu = len(current_extinction_grid)
    gradients = [0.0] * Nu
    # Iterate over all detector pixels and associated light paths [S1, unofficial]
    for d in range(len(rendered_images)):
        error = rendered_images[d] - ground_truth_images[d]
        for path in light_paths:
            path_gradient = compute_path_sensitivity(path, current_extinction_grid,
                                                     known_air_extinction,
                                                     known_air_albedo,
                                                     known_cloud_albedo,
                                                     phase_function_air,
                                                     phase_function_cloud,
                                                     voxel_origin,
                                                     voxel_size)
            for v in range(Nu):
                gradients[v] += error * path_gradient[v]
    # Update the extinction grid [S1, unofficial]
    updated_grid = [current_extinction_grid[v] - learning_rate * gradients[v] for v in range(Nu)]
    return updated_grid

def compute_path_sensitivity(path, extinction_grid, air_extinction, varpi_a, varpi_c, f_p_a, f_p_c, origin, size):
    """
    Computes S_{v,d} for all voxels v for a single light path.
    Returns a list of sensitivities [S_{1,d}, ..., S_{Nu,d}] [S1, unofficial].
    """
    Nu = len(extinction_grid)
    sensitivities = [0.0] * Nu
    B = len(path) - 1  # Number of segments
    for v in range(Nu):
        term1 = 0.0
        term2 = 0.0
        # First term: - sum of intersection lengths for b=0 to B [S1, unofficial]
        for b in range(B + 1):
            if b < len(path) - 1:
                p1 = path[b]
                p2 = path[b + 1]
                l_bv = calculate_intersection_length(p1, p2, origin, size, v)
                term1 -= l_bv
        # Second term: sum over segments b=0 to B-1 [S1, unofficial]
        for b in range(B):
            if is_point_in_voxel(path[b], origin, size, v):
                # Calculate scattering angle theta_{b-1,b} [S1, unofficial]
                if b == 0:
                    # For the first segment, the incoming direction is typically from the camera or light source [G]
                    # We approximate v_in as the segment direction itself for b=0 [G]
                    v_in = (path[1][0] - path[0][0], path[1][1] - path[0][1], path[1][2] - path[0][2])
                else:
                    v_in = (path[b][0] - path[b-1][0], path[b][1] - path[b-1][1], path[b][2] - path[b-1][2])
                v_out = (path[b+1][0] - path[b][0], path[b+1][1] - path[b][1], path[b+1][2] - path[b][2])
                theta = calculate_scattering_angle(v_in, v_out)
                
                # Calculate the coefficient inside the inverse [S1, unofficial]
                beta_v_c = extinction_grid[v]
                beta_v_a = air_extinction[v]
                ratio = (varpi_a * f_p_a(theta)) / (varpi_c * f_p_c(theta))
                coefficient = beta_v_c + ratio * beta_v_a
                
                # The source formula has a vector inverse notation. Interpreting as scalar inverse for the gradient component [G]
                if coefficient != 0:
                    term2 += 1.0 / coefficient
                else:
                    term2 += 0.0
                    
        sensitivities[v] = term1 + term2
        
    return sensitivities

def calculate_intersection_length(p1, p2, origin, size, v):
    # Standard ray-box intersection to find segment length inside voxel [G]
    min_x, max_x = origin[0] + v[0]*size, origin[0] + (v[0]+1)*size
    min_y, max_y = origin[1] + v[1]*size, origin[1] + (v[1]+1)*size
    min_z, max_z = origin[2] + v[2]*size, origin[2] + (v[2]+1)*size
    
    dx, dy, dz = p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]
    if dx == 0: t_min_x, t_max_x = (-float('inf'), float('inf')) if p1[0] < min_x else (float('inf'), -float('inf')) else (0.0, 0.0)
    else:
        t_min_x = (min_x - p1[0]) / dx
        t_max_x = (max_x - p1[0]) / dx
        if t_min_x > t_max_x: t_min_x, t_max_x = t_max_x, t_min_x
        
    if dy == 0: t_min_y, t_max_y = (-float('inf'), float('inf')) if p1[1] < min_y else (float('inf'), -float('inf')) else (0.0, 0.0)
    else:
        t_min_y = (min_y - p1[1]) / dy
        t_max_y = (max_y - p1[1]) / dy
        if t_min_y > t_max_y: t_min_y, t_max_y = t_max_y, t_min_y
        
    if t_min_x > t_max_y or t_min_y > t_max_x: return 0.0
    t_min = max(t_min_x, t_min_y)
    t_max = min(t_max_x, t_max_y)
    
    if dz == 0: t_min_z, t_max_z = (-float('inf'), float('inf')) if p1[2] < min_z else (float('inf'), -float('inf')) else (0.0, 0.0)
    else:
        t_min_z = (min_z - p1[2]) / dz
        t_max_z = (max_z - p1[2]) / dz
        if t_min_z > t_max_z: t_min_z, t_max_z = t_max_z, t_min_z
        
    if t_min > t_max_z or t_min_z > t_max: return 0.0
    t_min = max(t_min, t_min_z)
    t_max = min(t_max, t_max_z)
    
    if t_max < 0 or t_min > 1: return 0.0
    t_min = max(0.0, t_min)
    t_max = min(1.0, t_max)
    
    return math.sqrt((t_max - t_min)**2 * (dx**2 + dy**2 + dz**2))

def is_point_in_voxel(point, origin, size, v):
    # Check if point coordinates are within voxel bounds [G]
    min_x, max_x = origin[0] + v[0]*size, origin[0] + (v[0]+1)*size
    min_y, max_y = origin[1] + v[1]*size, origin[1] + (v[1]+1)*size
    min_z, max_z = origin[2] + v[2]*size, origin[2] + (v[2]+1)*size
    return min_x <= point[0] <= max_x and min_y <= point[1] <= max_y and min_z <= point[2] <= max_z

def calculate_scattering_angle(v_in, v_out):
    # Angle between vector (p_curr - p_prev) and (p_next - p_curr) [G]
    dot = v_in[0]*v_out[0] + v_in[1]*v_out[1] + v_in[2]*v_out[2]
    norm_in = math.sqrt(v_in[0]**2 + v_in[1]**2 + v_in[2]**2)
    norm_out = math.sqrt(v_out[0]**2 + v_out[1]**2 + v_out[2]**2)
    if norm_in == 0 or norm_out == 0: return 0.0
    cos_theta = max(-1.0, min(1.0, dot / (norm_in * norm_out)))
    return math.acos(cos_theta)
```

**Edge Cases and Pitfalls**
*   **Division by Zero:** The term $\left( \beta_v^c + \dots \right)^{-1}$ requires that the coefficient is non-zero. If $\beta_v^c$ and the air term are both zero, the gradient is undefined or infinite. A guard clause is required [G].
*   **Boundary Vertices:** The formula sums $b=0$ to $B-1$. The angle $\theta_{b-1,b}$ requires a previous vertex. For $b=0$, the "previous" vertex is typically the camera position or light source. The implementation must handle the vector definition for the first segment correctly [G].
*   **Voxel Intersection:** Calculating $l_{b,v}$ requires robust geometric intersection between line segments and voxel boxes. Degenerate cases (grazing incidence) should be handled to avoid numerical instability [G].

## Operating characteristics
*   **Time Complexity:** The gradient calculation requires iterating over all voxels $N_u$ and all path segments $B$ for each path. The complexity is $O(N_u \cdot B \cdot N_{paths})$ per iteration [G].
*   **Memory Complexity:** $O(N_u)$ to store the extinction grid and gradients [G].
*   **Strengths:** Provides an exact gradient for the specific scattering tomography inverse problem, enabling efficient optimization of cloud properties [S1, unofficial].
*   **Limitations:** Relies on the accuracy of the light path sampling. If paths do not traverse the cloud volume effectively, gradients may be noisy or zero [G]. The method assumes known air properties; errors in $\beta^a$ or $\varpi_a$ will propagate to $\beta^c$ [S1, unofficial].
*   **When to use:** When the goal is specifically to reconstruct the extinction coefficient distribution of clouds in a scene with known air properties [S1, unofficial].
*   **When not to use:** When the air properties are unknown, or when the scene contains other particle types not modeled by the two-component system [S1, unofficial].

## Background
Scattering Tomography was introduced in the context of inverse rendering and reusing light paths [S1, unofficial]. The method is part of a broader framework for differentiable volume rendering that aims to estimate physical scene parameters from images [S1, unofficial]. The specific gradient formula (Eq. 49) is derived in Appendix C.1 of the source paper [S1, unofficial]. The approach builds on the principles of differentiable volume rendering [G].

## Sources
[S1] Accelerating Inverse Rendering By Using a GPU and Reuse of Light Paths, https://doi.org/10.48550/arxiv.2110.00085, fetched 2026-10-26 (unofficial)
