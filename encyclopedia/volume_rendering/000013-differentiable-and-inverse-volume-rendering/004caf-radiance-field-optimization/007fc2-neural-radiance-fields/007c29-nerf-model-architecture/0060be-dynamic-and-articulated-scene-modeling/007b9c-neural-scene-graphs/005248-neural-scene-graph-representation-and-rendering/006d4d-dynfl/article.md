# DyNFL

Also called: Dynamic LiDAR Re-simulation Using Compositional Neural Fields

## Overview
DyNFL is a neural field-based approach for high-fidelity re-simulation of LiDAR scans in dynamic driving scenes [S1]. It processes LiDAR measurements and tracked bounding boxes of moving objects to construct an editable neural field comprising separately reconstructed static background and dynamic objects, allowing modification of viewpoints, object positions, and addition or removal of objects [S1]. Unlike static neural fields, DyNFL enables the composition of multiple neural assets through a ray drop test to manage occlusions and transparent surfaces, ensuring physical accuracy by modeling two-way transmittance [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of LiDAR scans $X = \{X_t\}_{t=1}^T$ compensated for ego-motion, and tracked bounding boxes $B = \{B^v_t\}_{v=1}^N$ for $N$ moving vehicles [S1]. Each scan $X_t$ consists of $n_t$ rays. Each ray $r$ is described by the tuple $(o, d, \zeta, e, p_d)$, where $o$ is the origin, $d$ is the direction, $\zeta$ is the range, $e$ is the intensity, and $p_d \in \{0, 1\}$ indicates if the ray is dropped due to insufficient returned radiant power [S1].
*   **Outputs:** A compositional neural field representation that can render LiDAR scans $X^{\text{tgt}}_t$ from novel viewpoints $T^{\text{tgt}}$, support object trajectory alteration, and allow insertion or removal of objects [S1].

**Data Structures:**
1.  **Static Neural Field ($F_{\text{static}}$):** Maps $(x, d) \to (s, e, p_d)$ [S1].
    *   $x \in \mathbb{R}^3$: Point coordinates.
    *   $d \in \mathbb{R}^3$: Ray direction.
    *   $s \in \mathbb{R}$: Signed distance.
    *   $e \in \mathbb{R}$: Intensity.
    *   $p_d \in [0, 1]$: Ray drop probability.
2.  **Dynamic Neural Fields ($\{F^v\}_{v=1}^N$):** One field per dynamic vehicle $v$ [S1].
    *   Operates in a canonical coordinate frame [S1].
    *   Inputs are transformed points and directions relative to the vehicle's canonical pose [S1].
3.  **Bounding Boxes:** $B^v_t \in \mathbb{R}^{3 \times 8}$, representing the 8 corners of the bounding box for vehicle $v$ at time $t$ in the world coordinate frame [S1].

**Method Steps:**

1.  **Scene Decomposition:** Decompose the scene into a static background and $N$ dynamic vehicles [S1].
2.  **Static Background Encoding:**
    *   For each point $x$ in the static background, compute the positional feature $f_{\text{pos}} \in \mathbb{R}^{32}$ using Multi-Resolution Hash Encoding (MRH) [S1].
    *   Compute the directional feature $f_{\text{dir}}$ by projecting the view direction $d$ onto the first 16 coefficients of the spherical harmonics basis [S1].
    *   Construct the ray feature $f_{\text{ray}} \in \mathbb{R}^{31}$ by concatenating the geometric feature $f_{\text{geo}}$ and $f_{\text{dir}}$ [S1].
    *   Use three Multilayer Perceptrons (MLPs) $f_s, f_e, f_{\text{drop}}$ to estimate properties:
        $$ (s, f_{\text{geo}}) = f_s(f_{\text{pos}}) $$
        $$ e = f_e(f_{\text{ray}}) $$
        $$ p_d = f_{\text{drop}}(f_{\text{ray}}) $$
        Here, $f_{\text{geo}} \in \mathbb{R}^{15}$ is the per-point geometric feature [S1].
3.  **Dynamic Vehicle Reconstruction:**
    *   Assume each dynamic object undergoes rigid motion [S1].
    *   For each vehicle $v$, identify scans $\{X^v_t\}_{t=1}^T$ and bounding boxes $\{B^v_t\}_{t=1}^T$ [S1].
    *   Define the first bounding box $B^v_1$ as the canonical box [S1].
    *   Estimate relative transformations $\{T_t \in SE(3)\}_{t=2}^T$ between subsequent bounding boxes and the canonical box [S1].
    *   Align points from all time steps to the canonical frame using these transformations [S1].
    *   Reconstruct the neural field $F^v$ in the canonical coordinate frame using the aligned points [S1].
4.  **Neural Field Composition (Rendering):**
    *   To render a ray $r$ from a target viewpoint, trace the ray through the scene [S1].
    *   Evaluate the static field $F_{\text{static}}$ and all dynamic fields $F^v$ [S1].
    *   Apply the **ray drop test**: Use the predicted drop probability $p_d$ to manage occlusions and transparent surfaces [S1]. If a ray is dropped by a preceding surface (static or dynamic), it does not contribute to the final intensity or range from subsequent surfaces [S1].
    *   Compose the results from individual fields to generate the final LiDAR measurement (range, intensity, drop status) [S1].
    *   For dynamic vehicles at time $t$, apply the inverse of the transformation $T_t$ to the ray origin and direction before querying $F^v$, effectively rendering the vehicle in its current pose [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_directional_feature(d):
    """Projects view direction d onto the first 16 coefficients of the spherical harmonics basis [S1]."""
    d = d / np.linalg.norm(d)
    x, y, z = d
    # Standard SH basis up to degree 3 (1+3+5+7=16 coefficients) [G]
    return np.array([
        1.0, z, x, y,
        z*z, x*z, y*z, x*x - y*y, x*y,
        z*z*z, x*z*z, y*z*z, x*x*z - y*y*z, x*x*y - y*y*y, x*x*x - 3*x*y*y, 3*x*x*y - y*y*y
    ])

def get_mrh_feature(x):
    """Multi-Resolution Hash Encoding lookup [S1]."""
    # [G] Standard hash grid implementation. Architecture/resolution details in supplementary [S1].
    # Returns a fixed-size vector. Mocked here for structural completeness.
    return np.random.randn(32)

def static_mlp_s(f_pos):
    """Static MLP fs. Maps positional feature to signed distance and geometric feature [S1]."""
    # [G] Standard MLP with ReLU. Dimensions: 32 -> 16 -> (1 + 15)
    h = np.maximum(0, np.random.randn(16, 32) @ f_pos)
    s = np.random.randn(1, 16) @ h
    f_geo = np.random.randn(15, 16) @ h
    return s[0], f_geo

def static_mlp_e(f_ray):
    """Intensity MLP fe. Input: f_ray (31,), Output: e (scalar) [S1]."""
    h = np.maximum(0, np.random.randn(16, 31) @ f_ray)
    return (np.random.randn(1, 16) @ h)[0]

def static_mlp_drop(f_ray):
    """Drop probability MLP fdrop. Input: f_ray (31,), Output: pd (scalar in [0,1]) [S1]."""
    h = np.maximum(0, np.random.randn(16, 31) @ f_ray)
    pd = (np.random.randn(1, 16) @ h)[0]
    return 1.0 / (1.0 + np.exp(-pd))

def sdf_ray_march(o, d, query_fn, max_steps=128, max_dist=100.0):
    """Standard SDF ray marching to find surface intersection [G]."""
    t = 0.0
    for _ in range(max_steps):
        if t > max_dist:
            return t, float('inf'), 0.0, 0.0
        x = o + t * d
        s, e, pd = query_fn(x, d)
        if s <= 0.0:
            return t, s, e, pd
        t += max(s, 1e-4)
    return t, s, e, pd

def render_ray_compositional(r_origin, r_direction, time_step, static_field, dynamic_fields):
    """
    Renders a single ray using compositional neural fields [S1].
    static_field: object with .query(x, d) -> (s, e, pd)
    dynamic_fields: list of objects with .inv_T(t), .query(x, d) -> (s, e, pd)
    """
    # 1. Query Static Field
    t_static, s_static, e_static, pd_static = sdf_ray_march(r_origin, r_direction, static_field.query)
    
    closest_t = t_static
    closest_e = e_static
    closest_pd = pd_static
    hit_type = 'static'

    # 2. Query Dynamic Fields
    for v in dynamic_fields:
        # Transform ray to canonical frame [S1]
        inv_T = v.inv_T(time_step)
        c_o = inv_T[:3, :3] @ r_origin + inv_T[:3, 3]
        c_d = inv_T[:3, :3] @ r_direction
        
        t_dyn, s_dyn, e_dyn, pd_dyn = sdf_ray_march(c_o, c_d, v.query)
        
        # Find closest hit (minimum positive distance along ray)
        if t_dyn < closest_t:
            closest_t = t_dyn
            closest_e = e_dyn
            closest_pd = pd_dyn
            hit_type = 'dynamic'

    # 3. Composition and Ray Drop Test [S1]
    # Apply drop test based on predicted probability
    if closest_pd > 0.5:
        return closest_t, closest_e, 1.0
    return closest_t, closest_e, 0.0
```

**Parameters:**
*   **MRH Resolution:** Not given in the sources.
*   **SH Basis:** First 16 coefficients [S1].
*   **Feature Dimensions:** $f_{\text{pos}} \in \mathbb{R}^{32}$, $f_{\text{geo}} \in \mathbb{R}^{15}$, $f_{\text{dir}} \in \mathbb{R}^{16}$, $f_{\text{ray}} \in \mathbb{R}^{31}$ [S1].
*   **MLP Architectures:** Not given in the sources (refer to supplementary material) [S1].

**Edge Cases and Pitfalls:**
*   **Ego-motion Compensation:** LiDAR scans must be compensated for ego-motion before decomposition [S1].
*   **Rigid Motion Assumption:** Dynamic vehicles are assumed to undergo rigid motion; non-rigid deformation is not supported [S1].
*   **Ray Drop Probability:** The interpretation of $p_d$ as a probability for occlusion/transparent surfaces requires careful integration during rendering to maintain physical accuracy [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** DyNFL outperforms baseline models in range and intensity estimates [S1]. Synthetic outputs show higher agreement with real scans on object detection and segmentation tasks [S1].
*   **Strengths:** High-fidelity re-simulation, editable neural field (viewpoint, object position, add/remove objects), physical accuracy (two-way transmittance, beam width) [S1].
*   **Limitations:** Limited to dynamic driving scenes with rigidly moving objects. Requires tracked bounding boxes for dynamic objects [S1].
*   **When to use:** When high-fidelity LiDAR re-simulation in dynamic environments with editing capabilities is required [S1].
*   **When not to use:** For static scenes only (use NFL) or when physical sensor properties like two-way transmittance are not critical (UniSim may suffice) [S1].

## Background
DyNFL was introduced by Hanfeng Wu, Xingxing Zuo, Stefan Leutenegger, Or Litany, Konrad Schindler, and Shengyu Huang in 2024 [S1]. It builds upon NFL (Neural LiDar Fields) by adding a method for compositing neural fields to handle dynamic scenes, whereas NFL is limited to static scenes [S1]. It addresses the gap between physical fidelity and flexible editing in dynamic scene simulation [S1].

## Sources
[S1] Dynamic LiDAR Re-Simulation Using Compositional Neural Fields, https://doi.org/10.1109/cvpr52733.2024.01889, fetched 2026-10-30
