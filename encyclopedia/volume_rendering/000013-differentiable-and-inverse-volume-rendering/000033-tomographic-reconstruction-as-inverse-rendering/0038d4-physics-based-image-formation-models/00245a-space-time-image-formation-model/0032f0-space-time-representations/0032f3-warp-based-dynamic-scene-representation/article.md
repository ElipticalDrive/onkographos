# Warp-based Dynamic Scene Representation

Also called: Deformation-based representations, Warp-based methods, Warping-based Dynamic Scene Representation

## Overview
Warp-based dynamic scene representations model temporal changes by learning a temporally global 3D canonical representation and a learnable, time-dependent deformation field that warps canonical space to match observed scenes at each timestep [S1][S2, unofficial]. This approach ensures long-term correspondence, allowing for consistent novel view synthesis and smooth interpolation in the time dimension [S1]. Unlike parent [Space-time representations](6885-space-time-representations.md), which extend the query space to include time directly, warp-based methods separate geometry and motion by composing a static representation $F$ with a deformation network $T$ [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D points $p$ in world space, camera parameters $\mathcal{C}$ (or canonical camera configuration $\mathcal{C}_0$), viewing direction $\mathbf{d}$, and time $t$ [S1].
*   **Outputs:** Radiance and volume density $\xi$ (or color/intensity) [S1].

**Data Structures:**
1.  **Static Representation ($F$):** A function mapping canonical coordinates to field values, implemented as an MLP, voxel grid, or other implicit/explicit structure [S1][S2, unofficial].
2.  **Deformation Field ($T$):** A function mapping dynamic coordinates to canonical coordinates (or vice versa), modeled as an MLP, polynomial, Fourier transform, or learned basis function [S1].

**Method Steps:**
1.  **Canonical Space Learning:** Obtain a canonical space representation of the scene, which serves as a static reference configuration [S2, unofficial].
2.  **Deformation Field Learning:** Learn a deformation field $T$ that models the motion [S1].
    *   *Backward Warp:* Maps deformed states (observed at time $t$) back to the canonical representation [S1].
    *   *Forward Warp:* Provides a smooth and continuous deformation mapping from canonical space to dynamic time steps [S1]. Forward warping is preferred to mitigate discontinuities inherent in backward warping [S1].
3.  **Composition:** The final scene function $f$ is the composition of the static representation and the deformation field:
    $$f = F \circ T$$
    Specifically:
    $$T : (p, \mathcal{C}_0) \rightarrow p'$$
    $$F : p'[\mathbf{d}; \mathcal{C}] \rightarrow \xi$$
    where $p$ is the point in dynamic space, $p'$ is the corresponding point in canonical space, $\mathcal{C}_0$ is the canonical camera configuration, $\mathbf{d}$ is the viewing direction, $\mathcal{C}$ represents camera parameters, and $\xi$ is the output field value [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_direction(point, camera_center):
    """Compute normalized viewing direction from camera center to point."""
    dx = point[0] - camera_center[0]
    dy = point[1] - camera_center[1]
    dz = point[2] - camera_center[2]
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    if length == 0:
        return (0.0, 0.0, 1.0)
    return (dx/length, dy/length, dz/length)

def warp_based_render(point_p, time_t, camera_params, static_rep, deformation_net):
    """
    Renders a point in a dynamic scene using warp-based representation.
    
    Args:
        point_p: 3D point in dynamic world space.
        time_t: Float, current timestamp.
        camera_params: Dict containing 'center' (3D) and other extrinsics/intrinsics.
        static_rep: Function F mapping canonical points, direction, and camera params to field values.
        deformation_net: Function T mapping dynamic points and canonical camera config to canonical points.
        
    Returns:
        xi: Radiance and/or density.
    """
    # Step 1: Warp dynamic point to canonical space
    # T maps (p, C_0) -> p'
    canonical_point_p_prime = deformation_net(point_p, camera_params['center'])
    
    # Step 2: Query static representation with canonical point
    # F maps p'[d; C] -> xi
    direction_d = compute_direction(point_p, camera_params['center'])
    xi = static_rep(canonical_point_p_prime, direction_d, camera_params)
    
    return xi
```

**Parameters:**
*   **Deformation Network Architecture:** MLP, polynomial basis, Fourier features, or learned basis functions [S1].
*   **Warp Direction:** Backward (dynamic to canonical) or Forward (canonical to dynamic) [S1].

**Edge Cases and Pitfalls:**
*   **Discontinuous Mapping:** Backward warps often result in discontinuous mappings because various object configurations can occupy the same spatial location at different times [S1].
*   **Topology Changes:** Warp-based methods struggle with topology changes, limiting their applicability primarily to object-level modeling where the object maintains a consistent structure over time [S1].

## Subtopics

### DeVRF
DeVRF adapts NeRF-like volume rendering frameworks with explicit 3D representations to dynamic scenes by combining an explicit voxel-based canonical 3D volumetric grid with a 4D deformation field [S1]. It solves the problem of efficiently learning non-rigid motion in dynamic scenes by employing a static-to-dynamic learning paradigm: first learning the static scene representation from multi-view stills, then learning the deformation from a few-view dynamic sequence [S1][S2, unofficial]. This approach allows for much faster convergence than fully implicit networks and simplifies the learning of 4D voxel deformation fields using limited dynamic data [S1][S2, unofficial].

### Canonical-Space Dynamics Modeling
This variant uses dynamics modules to learn canonical-space transitions over time for object-centric voxel representations, enabling deformation from an initial timestamp to arbitrary time $t$ [S3, unofficial].
*   **Definition:** Uses a dynamics module $f_\psi$ to learn the deformation field from the initial timestamp ($V_{t=1}$) to its canonical space variations over time [S3, unofficial].
*   **Steps:**
    1.  Predict position movement $\Delta x_i = f_\psi(x_i, t)$ for a given 3D point $x_i$ at arbitrary time [S3, unofficial].
    2.  Transform $x_i$ to scene position at the first moment by computing $x_i + \Delta x_i$ [S3, unofficial].
    3.  In the warmup stage, use $f_{\xi'}$ to model forward movement $\Delta x'$ from initial movement to timestamp $t$ for cycle-consistency loss and connected components initialization [S3, unofficial].
*   **Parameters:**
    *   $f_\psi$: Deformation network mapping $(x_i, t)$ to $\Delta x_i$ [S3, unofficial].
    *   $f_{\xi'}$: Forward dynamics module used during the warmup stage [S3, unofficial].

## Operating characteristics
*   **Strengths:** Ensures long-term correspondence, allowing for consistent novel view synthesis and smooth interpolation in the time dimension [S1]. Separating static and dynamic components can simplify learning [S1].
*   **Limitations:** Struggles with topology changes, limiting applicability to object-level modeling with consistent structure [S1]. Backward warping can introduce discontinuities [S1].
*   **Complexity:** Depends on the deformation field modeling (MLP vs. explicit basis). MLP-based approaches are flexible but may require more data to converge compared to explicit voxel-based variants like DeVRF [S1][S2, unofficial].

## Background
Warp-based methods were introduced to address the limitations of static NeRFs in dynamic scenes [S2, unofficial]. D-NeRF is cited as the pioneer work introducing a deformation field to NeRF to model dynamic scenes in canonical space [S2, unofficial]. The approach splits learning into encoding the scene into canonical space and mapping this representation to the deformed scene at a specific time [S2, unofficial]. Other notable works in this category include Nerfies and various recent advances [S1][S2, unofficial].

## Sources
[S1] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S2] Dynamic Scene Reconstruction: Recent Advance in Real-time Rendering and Streaming, https://doi.org/10.48550/arXiv.2503.08166, fetched 2026-10-29 (unofficial)
[S3] DynaVol: Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization, https://doi.org/10.48550/arxiv.2305.00393, fetched 2026-10-26 (unofficial)
