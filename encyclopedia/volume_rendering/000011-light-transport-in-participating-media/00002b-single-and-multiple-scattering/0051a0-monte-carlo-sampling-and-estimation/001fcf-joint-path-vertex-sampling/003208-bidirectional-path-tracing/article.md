# Bidirectional Path Tracing

Also called: BPT

## Overview
Bidirectional Path Tracing (BPT) is a stochastic light transport algorithm that constructs full light paths by independently tracing subpaths from both light sources and the eye, then connecting their endpoints with a deterministic segment [S1, S2][S4, book]. It solves the problem of high variance in unidirectional path tracing for participating media, particularly in scenes with refractive boundaries or complex scattering, by combining the importance sampling benefits of light tracing and eye tracing [S2, S3]. Unlike unidirectional methods, BPT is view-dependent and allows for progressive image quality improvement, starting from a crude approximation [S4, book]. It sets itself apart from its siblings by explicitly constructing two independent subpaths and connecting them, whereas [Bridge Sampling](3881-bridge-sampling.md) and [Virtual ray lights (VRLs)](6665-virtual-ray-lights-vrls.md) use different connection strategies or auxiliary structures [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene geometry, participating media properties (scattering coefficient $\sigma_s$, extinction coefficient $\sigma_t$, phase function $p$), light source emission $L_e$, camera position and orientation [G].
*   **Outputs:** Unbiased estimator for radiance $L$ at the camera [S2].

**Data Structures:**
*   **Light Subpath:** A sequence of vertices $\mathbf{y}_0, \mathbf{y}_1, \dots, \mathbf{y}_s$, where $\mathbf{y}_0$ is the light emission point and $\mathbf{y}_i$ are scattering events [S1, S5].
*   **Eye Subpath:** A sequence of vertices $\mathbf{z}_0, \mathbf{z}_1, \dots, \mathbf{z}_t$, where $\mathbf{z}_0$ is the camera position and $\mathbf{z}_i$ are scattering events [S1, S5].
*   **Transmittance:** $T(\bar{\mathbf{y}})$ and $T(\bar{\mathbf{z}})$ representing the probability of light traveling from the start to the end of the subpath without scattering [S5].

**Numbered Steps:**
1.  **Trace Light Subpath:** Initiate a random walk from the light source. Sample interaction points within the media using a function of the extinction coefficient $\kappa_t$ (or $\sigma_t$) [S2][S4, book]. Compute the scattering direction using a phase function, such as the Schlick phase function [S2][S4, book]. Store vertices $\mathbf{y}_0, \dots, \mathbf{y}_s$ [G].
2.  **Trace Eye Subpath:** Initiate a random walk from the eye point (light gathering). Sample interaction points within the media similarly to the light subpath [S2][S4, book]. Store vertices $\mathbf{z}_0, \dots, \mathbf{z}_t$ [G].
3.  **Connect Subpaths:** For each pair of vertices $(\mathbf{y}_{s-1}, \mathbf{z}_{t-1})$ from the light and eye subpaths respectively, attempt to connect them with a shadow ray [S2][S4, book].
4.  **Check Occlusion:** Determine if the shadow ray is occluded by geometry or other media [S2][S4, book]. If not occluded, the connection constitutes a valid transport path [S2][S4, book].
5.  **Compute Contribution:** Calculate the illumination contribution for each valid path using the BPT estimator formula [S5].
6.  **Weight Contributions:** Use the balance heuristic to weight the illumination contributions from different path configurations (different $s$ and $t$) to obtain an unbiased estimator [S2][S4, book].

**Formulas:**
The BPT estimator for a path with $s$ vertices in the light subpath and $t = k + 1 - s$ vertices in the camera subpath is [S5]:

$$
\langle I \rangle_{\text{BPT},s} = L_e(\mathbf{y}_0) \frac{T(\bar{\mathbf{y}})}{p(\bar{\mathbf{y}})} \rho(\mathbf{y}_{s-1}) T_t(\mathbf{y}_{s-1}, \mathbf{z}_{t-1}) G(\mathbf{y}_{s-1}, \mathbf{z}_{t-1}) \rho(\mathbf{z}_{t-1}) \frac{T(\bar{\mathbf{z}})}{p(\bar{\mathbf{z}})} W_e(\mathbf{z}_0)
$$

Where:
*   $s$: Number of vertices in the light subpath.
*   $t$: Number of vertices in the camera subpath, $t = k + 1 - s$.
*   $L_e(\mathbf{y}_0)$: Emitted radiance from the light source.
*   $T(\bar{\mathbf{y}})$: Transmittance along the light subpath.
*   $p(\bar{\mathbf{y}})$: Probability density of generating the light subpath.
*   $\rho(\mathbf{y}_{s-1})$: Scattering function (phase function) at the last light vertex.
*   $T_t(\mathbf{y}_{s-1}, \mathbf{z}_{t-1})$: Transmittance between the connection vertices.
*   $G(\mathbf{y}_{s-1}, \mathbf{z}_{t-1})$: Geometry factor between the connection vertices.
*   $\rho(\mathbf{z}_{t-1})$: Scattering function at the last eye vertex.
*   $T(\bar{\mathbf{z}})$: Transmittance along the eye subpath.
*   $p(\bar{\mathbf{z}})$: Probability density of generating the eye subpath.
*   $W_e(\mathbf{z}_0)$: Emitted radiance from the camera (often 1 or sensor sensitivity).

The PDF for the BPT configuration is [S5]:
$$
p_{\text{BPT},s} = p(\bar{\mathbf{y}})p(\bar{\mathbf{z}})
$$

**Parameters:**
*   **Balance Heuristic Exponent ($\beta$):** Typically $\beta=1$ for the balance heuristic [S6]. $\beta \to \infty$ yields the maximum heuristic [S6].

**Edge Cases and Pitfalls:**
*   **Vertex-Vertex Connections:** Connecting vertices from independent subpaths can lead to high variance, potentially infinite variance, because none of the terms for the connecting segment are importance sampled [S1].
*   **Heterogeneous Media:** In heterogeneous media, propagation densities are not analytically computable and must be approximated [S6]. Using certain approximation algorithms for density estimation in Multiple Importance Sampling (MIS) can fail to satisfy the condition that weights sum to one in expectation, introducing bias [S6].
*   **Anisotropic Media:** Many methods introduce errors in anisotropic media; BPT is noted as the only unbiased method mentioned for anisotropic media in some surveys [S4, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_direction():
    """Sample a random direction on the unit sphere [G]."""
    u1 = random.uniform(0, 1)
    u2 = random.uniform(0, 1)
    theta = 2.0 * math.pi * u1
    phi = math.acos(2.0 * u2 - 1.0)
    return (math.sin(phi)*math.cos(theta), math.sin(phi)*math.sin(theta), math.cos(phi))

def sample_distance(sigma_t_func, pos):
    """Sample distance using extinction coefficient sigma_t [G]."""
    u = random.uniform(0, 1)
    sigma_t = sigma_t_func(pos)
    if sigma_t <= 0:
        return float('inf')
    return -math.log(1.0 - u) / sigma_t

def compute_transmittance(subpath, sigma_t_func):
    """Compute transmittance along a subpath."""
    T = 1.0
    for i in range(len(subpath) - 1):
        p1, p2 = subpath[i], subpath[i+1]
        dist = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2 + (p2[2]-p1[2])**2)
        sigma_t = sigma_t_func(p1)
        T *= math.exp(-sigma_t * dist)
    return T

def compute_transmittance_between(p1, p2, sigma_t_func):
    """Compute transmittance along a segment."""
    dist = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2 + (p2[2]-p1[2])**2)
    # Approximate sigma_t at midpoint for heterogeneous media [G]
    mid = ((p1[0]+p2[0])/2, (p1[1]+p2[1])/2, (p1[2]+p2[2])/2)
    sigma_t = sigma_t_func(mid)
    return math.exp(-sigma_t * dist)

def compute_geometry_factor(p1, p2):
    """Compute geometry factor G = 1 / |p1-p2|^2 for volume scattering [G]."""
    dist_sq = (p2[0]-p1[0])**2 + (p2[1]-p1[1])**2 + (p2[2]-p1[2])**2
    return 1.0 / dist_sq if dist_sq > 0 else 0.0

def trace_subpath(start_pos, start_dir, sigma_t_func, phase_func, max_depth):
    """Trace a random walk subpath [G]."""
    path = [start_pos]
    current_pos = start_pos
    current_dir = start_dir
    for _ in range(max_depth):
        dist = sample_distance(sigma_t_func, current_pos)
        next_pos = (current_pos[0] + dist*current_dir[0], current_pos[1] + dist*current_dir[1], current_pos[2] + dist*current_dir[2])
        # Assume next_pos is in medium for simplicity; in practice, check bounds
        path.append(next_pos)
        current_dir = phase_func(current_dir)
        current_pos = next_pos
    return path

def bidirectional_path_tracing(sigma_t_func, phase_func, light_radiance, camera_sensitivity, max_depth):
    total_radiance = 0.0
    
    # Trace light subpath
    light_dir = sample_direction()
    light_subpath = trace_subpath((0,0,0), light_dir, sigma_t_func, phase_func, max_depth)
    
    # Trace eye subpath
    eye_dir = sample_direction()
    eye_subpath = trace_subpath((0,0,10), eye_dir, sigma_t_func, phase_func, max_depth)
    
    # Connect subpaths
    for s in range(1, len(light_subpath)):
        for t in range(1, len(eye_subpath)):
            y_vertex = light_subpath[s - 1]
            z_vertex = eye_subpath[t - 1]
            
            # Check occlusion (simplified)
            # In practice, cast a shadow ray from y_vertex to z_vertex
            
            T_y = compute_transmittance(light_subpath, sigma_t_func)
            T_z = compute_transmittance(eye_subpath, sigma_t_func)
            T_t = compute_transmittance_between(y_vertex, z_vertex, sigma_t_func)
            G = compute_geometry_factor(y_vertex, z_vertex)
            rho_y = phase_func(None) # Simplified phase function evaluation
            rho_z = phase_func(None)
            
            # PDFs are computed during subpath tracing [G]
            p_y = 1.0 
            p_z = 1.0
            
            contribution = (
                light_radiance *
                (T_y / p_y) *
                rho_y *
                T_t *
                G *
                rho_z *
                (T_z / p_z) *
                camera_sensitivity
            )
            
            # Balance heuristic weight [S2]
            weight = 1.0 / (len(light_subpath) * len(eye_subpath))
            total_radiance += contribution * weight
            
    return total_radiance
```

## Subtopics

### [Bidirectional Path-Space Differentiable Rendering](7618-bidirectional-path-space-differentiable-rendering.md)
Computes gradients of a rendering equation with respect to scene parameters by constructing a differentiable path space using both light and eye subpaths. It sets itself apart from unidirectional differentiable methods by leveraging the bidirectional structure of [Bidirectional Path Tracing](6666-bidirectional-path-tracing.md) to reduce variance in gradient estimation for complex light transport, specifically addressing the discontinuities inherent in path-space derivatives.

### [Primary Sample Space Transformation Layout](9592-primary-sample-space-transformation-layout.md)
A data layout for storing the primary sample vector $\bar{u}$ in Bidirectional Path Tracing (BDPT) to ensure that small changes in the sample space $U$ correspond to small changes in the path space $P$. It solves the problem of sample correlation in heterogeneous participating media by separating random numbers for eye/light subpaths and between scattering/propagation steps, unlike standard BDPT which uses successive dimensions of $U$ directly.

### [Unified Path-based Photon Path (UPBP) Recursive Weight Calculation](10612-unified-path-based-photon-path-upbp-recursive-weight-calcula.md)
UPBP Recursive Weight Calculation is a recursive algorithm for computing the Multiple Importance Sampling (MIS) weight $w_{v,s,t}$ for a light path formed by connecting a light subpath with $s$ vertices and a camera subpath with $t$ vertices using technique $v$. It solves the problem of efficiently computing path weights by caching partial sums that remain constant as subpaths are extended, avoiding the storage of full path weights. Unlike methods that store full path weights, UPBP stores only the recursive $d$-quantities, which are updated incrementally as the subpath is traced.

### [Path Tracing Estimators for Refractive Radiative Transfer](23207-path-tracing-estimators-for-refractive-radiative-transfer.md)
Path tracing estimators for refractive radiative transfer solve the problem of unbiasedly estimating light transport in participating media where the refractive index varies spatially, causing light rays to follow curved trajectories rather than straight lines. What sets this family apart from standard path tracing in homogeneous media is the requirement that direct connections between vertices must satisfy Hamilton's equations to find valid curved paths, rather than simply drawing straight lines.

### Bidirectional Path Tracing with Approximate Densities
An adaptation of BDPT for participating media where propagation densities $p_i$ are approximated because they are not analytically computable in heterogeneous media [S6]. It approximates $\tau$ by a deterministic quadrature rule to ensure weights produced by the power heuristic sum up to one, preserving the good properties of the heuristics without introducing bias [S6]. The multi-sample estimator is $F = \sum_{i=1}^n \frac{1}{n_i} \sum_{j=1}^{n_i} w_{ij}(x_{i,j}) \frac{f(x)}{p_i(x_{i,j})}$ [S6]. The exponent $\beta$ in the power heuristic $w_s(x) = \frac{p_s^\beta(x)}{\sum_i p_i^\beta(x)}$ determines the heuristic type: $\beta=1$ is the balance heuristic, $\beta \to \infty$ is the maximum heuristic [S6]. Using Algorithm 2 to approximate $\tau$ for density estimation in MIS fails condition (17) (weights summing to 1 in expectation) for all but the maximum heuristic [S6].

## Operating characteristics
*   **Time and Memory Complexity:** BPT requires tracing two subpaths, doubling the sampling effort compared to unidirectional path tracing for a single path configuration [G]. However, it generates $k+2$ different sampling techniques for a $k$-length path, allowing for more efficient coverage of the path space [S5]. Memory usage is proportional to the maximum path depth, storing the vertices of both subpaths [G].
*   **Measured Performance:** BPT is view-dependent, allowing for progressive image quality improvement starting from a crude approximation, unlike light tracing which produces partial solutions that are not useful in short times [S4, book]. It is particularly effective in scenes with refractive boundaries, where it improves convergence rate compared to unidirectional path tracing [S3].
*   **Scaling:** Performance scales with the number of vertices in the subpaths and the number of connections attempted. In heterogeneous media, the need to approximate densities can add computational overhead [S6].
*   **Strengths and Limitations:** BPT is unbiased and effective for complex light transport, including anisotropic media [S4, book]. However, vertex-vertex connections can lead to high variance, potentially infinite variance, because the connecting segment is not importance sampled [S1]. It is also more complex to implement than unidirectional path tracing due to the need to manage two subpaths and multiple connection techniques [G].
*   **When to Use:** Use BPT when dealing with participating media with refractive boundaries, anisotropic scattering, or when high variance in unidirectional methods is observed [S3][S4, book]. It is suitable for offline rendering where unbiased results are required [G].
*   **When Not to Use:** Avoid BPT for simple scenes with homogeneous media where unidirectional path tracing is sufficient and faster [G]. Also, be cautious in highly heterogeneous media where density approximation errors can introduce bias if not handled carefully [S6].

## Background
Bidirectional Path Tracing was introduced by Lafortune and Willems to improve convergence rates for light transport with refractive boundaries [S3][S4, book]. It combines the concepts of light tracing (random walks from light sources) and eye tracing (random walks from the eye point) to compute an unbiased estimator for radiance [S2][S4, book]. The method was later extended to participating media, where it traces random walks from both light sources and the eye point, connecting intersection points with shadow rays to form transport paths [S4, book]. The balance heuristic is commonly used to weight the illumination contributions from different path configurations [S2][S4, book]. BPT is noted as the only unbiased method for anisotropic media in some surveys [S4, book].

## Sources
[S1] Joint importance sampling of low-order volumetric scattering, https://doi.org/10.1145/2508363.2508411, fetched 2026-10-28
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S3] A survey on rendering homogeneous participating media, https://doi.org/10.1007/s41095-021-0249-1, fetched 2026-10-26
[S4] Global Illumination Techniques for the Simulation of Participating Media, https://inria.hal.science/inria-00510096v1, fetched 2026-10-26 (book)
[S5] Efficient Hardware Acceleration of Robust Volumetric Light Transport Simulation, https://doi.org/10.1111/cgf.14802, fetched 2026-10-27
[S6] Unbiased Global Illumination with Participating Media, http://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/ugiwpm.pdf, fetched 2026-10-30
