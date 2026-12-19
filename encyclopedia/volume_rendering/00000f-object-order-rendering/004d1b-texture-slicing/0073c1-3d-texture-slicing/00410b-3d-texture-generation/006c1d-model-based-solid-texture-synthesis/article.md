# Model-based Solid Texture Synthesis

Also called: Clipping-Aware Texture Synthesis Control, Guided Solid Texture Synthesis, Material Guided Solid Texture Synthesis, Medial-coordinate guided texture synthesis, Model-based Solid Texture Synthesis for Anatomic Volume Illustration, Model-based Texture Synthesis Control, Vector Guided Solid Texture Synthesis

## Overview
Model-based Solid Texture Synthesis is an iterative optimization method that generates 3D solid textures from 2D exemplars, guided by model-based vector fields and material transition fields [S1, unofficial]. It solves the problem of visualizing orientation, internal structure, and local properties of anatomical objects where imaging modalities like CT or MRI lack structural detail [S1, unofficial]. It sets itself apart from siblings like [Isotropic Texture Synthesis](13939-isotropic-texture-synthesis.md) by enforcing progressive texture variation along specific anatomical axes (along, across, through) rather than uniform distribution, and from [3D Texture Generation via Slicing](4891-3d-texture-generation-via-slicing.md) by synthesizing textures "in-place" in world space using a dense voxel grid rather than mapping pre-computed 2D slices [S1, unofficial].

## How it works
**Inputs:**
1. A 3D triangular mesh model of an anatomical object [S1, unofficial].
2. A model-based coordinate system (typically derived from medial representations or "m-reps") providing $u$ (along-object), $v$ (around-object), and $\tau$ (through-object) coordinates [S1, unofficial].
3. A predetermined set of 2D exemplar textures ($e$) and their corresponding feature images ($e_f$, e.g., signed distance fields) and material transition images ($e_t$) [S1, unofficial].

**Outputs:**
A 3D volumetric solid texture ($s$) representing the anatomical structure, stored as a dense voxel array [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A dense 3D array covering the target model [S1, unofficial].
*   **Vector Fields:** Three 3D volumetric vector fields: $d_u = \nabla u$, $d_v = \nabla v$, and $d_\tau = \nabla \tau$ [S1, unofficial]. These are not necessarily orthogonal in Cartesian space [S1, unofficial].
*   **Transition Field:** A 3D scalar field $s_t$ representing material transitions, computed by thresholding $\tau$ values [S1, unofficial].
*   **Neighborhoods:** For a voxel $w$ and axis $i \in \{x, y, z\}$, $s_{w,i}$ is the local neighborhood in the synthesized texture, and $e_{w,i}$ is the corresponding neighborhood in the exemplar [S1, unofficial].

**Parameters:**
*   $N$: Number of optimization iterations.
*   $r$: The norm used in the energy function (typically $L_p$ norm, specific $p$ not specified in sources) [S1, unofficial].
*   `threshold`: A scalar value for the material transition constraint $||s_{t,w,i} - e_{t,w,i}|| < \text{threshold}$ [S1, unofficial].
*   Neighborhood size: User-settable spatial extent of the search window [S1, unofficial].
*   Transition region thresholds: User-settable parameters controlling boundaries between texture synthesis zones [S1, unofficial].

**Preprocessing:**
1.  **Vector Field Computation:** Compute $d_u, d_v, d_\tau$ from the gradients of the $u, v, \tau$ coordinates [S1, unofficial]. Apply Laplacian smoothing to these fields to obtain smooth streamlines [S1, unofficial].
2.  **Transition Field Computation:** Compute $s_t$ by thresholding $\tau$ values to classify regions (e.g., distinguishing bone from endosteum) and smoothing the result [S1, unofficial].
3.  **Color Matching:** If multiple exemplar textures are used (e.g., for longitudinal vs. axial directions), apply a color transfer method (e.g., [WAM02]) to match their colors, preventing the synthesis from introducing colors absent from the exemplars [S1, unofficial].
4.  **Synthesis Order:** Compute streamlines from the smoothed 3D vector fields and synthesize along these streamlines to preserve structural features along the orientation field [S1, unofficial].

**Algorithm:**
The synthesis is an iterative optimization process [S1, unofficial]. For each voxel $w$, the algorithm minimizes an energy function $E_t$ that measures the difference between local neighborhoods in the synthesized texture $s$ and the exemplar $e$ [S1, unofficial].

The energy function is defined as:
$$ E_t (s; \{e\}) = \sum_{w} \sum_{i \in \{x,y,z\}} ||s_{w,i} - e_{w,i} ||_r $$
where $w$ iterates over all voxels and $i$ iterates over the spatial axes [S1, unofficial].

The material constraint restricts the search to exemplar pixels that match the local material transition:
$$ ||s_{t,w,i} - e_{t,w,i}|| < \text{threshold} $$
where $s_t$ is the synthesized transition field and $e_t$ is the exemplar transition image [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def model_based_solid_texture_synthesis(voxel_grid, m_reps, exemplars, N, threshold, neighborhood_radius):
    # Preprocessing
    du = laplacian_smooth(gradient(m_reps['u']))
    dv = laplacian_smooth(gradient(m_reps['v']))
    dtau = laplacian_smooth(gradient(m_reps['tau']))
    st = compute_transition_field(m_reps['tau'], threshold)
    exemplars = color_transfer_match(exemplars)
    voxel_order = compute_streamline_order(du, dv, dtau, voxel_grid)

    # Initialization
    s = np.zeros_like(m_reps['tau'])
    st_synth = np.zeros_like(m_reps['tau'])
    for w in voxel_grid:
        s[w] = np.random.choice(exemplars[0]['e'].flatten())
        st_synth[w] = np.random.choice(exemplars[0]['et'].flatten())

    e_w = [np.random.choice(ex['e'].flatten()) for ex in exemplars]
    et_w = [np.random.choice(ex['et'].flatten()) for ex in exemplars]

    for n in range(N):
        for w in voxel_order:
            Rw = compute_rotation_matrix(du[w], dv[w], dtau[w])
            best_s_w = s[w]
            best_e_w = None
            min_energy = np.inf

            for i in range(3):  # axes x, y, z
                sw_i = get_neighborhood(s, w, i, neighborhood_radius)
                srw_i = rotate_neighborhood(sw_i, Rw)
                stw_i = get_neighborhood(st_synth, w, i, neighborhood_radius)
                strw_i = rotate_neighborhood(stw_i, Rw)

                for e_idx, ex in enumerate(exemplars):
                    etw_i = get_neighborhood(ex['et'], (0, 0, 0), i, neighborhood_radius)
                    if np.linalg.norm(etw_i - strw_i) < threshold:
                        ew_i = find_nearest_neighbor_in_exemplar(srw_i, ex['e'], i)
                        energy = np.linalg.norm(sw_i - ew_i, ord=2)
                        if energy < min_energy:
                            min_energy = energy
                            best_s_w = sw_i
                            best_e_w = ex['e']

            s[w] = best_s_w
            if best_e_w == e_w:
                s[w] = s[w]
                break
    return s

# Helper definitions (standard operations)
def gradient(field):
    return np.gradient(field)

def laplacian_smooth(field, iterations=5):
    smoothed = field.copy()
    for _ in range(iterations):
        laplacian = np.zeros_like(field)
        for axis in range(3):
            laplacian += np.roll(field, 1, axis=axis) + np.roll(field, -1, axis=axis) - 2 * field
        smoothed += 0.1 * laplacian
    return smoothed

def compute_transition_field(tau_field, threshold_val):
    return (tau_field > threshold_val).astype(float)

def color_transfer_match(exemplars):
    if len(exemplars) <= 1: return exemplars
    base_mean, base_std = exemplars[0]['e'].mean(), exemplars[0]['e'].std()
    for ex in exemplars[1:]:
        ex['e'] = (ex['e'] - ex['e'].mean()) / ex['e'].std() * base_std + base_mean
    return exemplars

def compute_streamline_order(du, dv, dtau, voxels):
    return sorted(voxels, key=lambda v: m_reps['tau'][v])

def get_neighborhood(data, center, axis, radius):
    slices = []
    for d in range(-radius, radius + 1):
        if axis == 0: slices.append(data[center[0]+d, center[1], center[2]])
        elif axis == 1: slices.append(data[center[0], center[1]+d, center[2]])
        else: slices.append(data[center[0], center[1], center[2]+d])
    return np.array(slices)

def rotate_neighborhood(neighborhood, R):
    vecs = neighborhood.reshape(-1, 3)
    return (vecs @ R.T).reshape(neighborhood.shape)

def compute_rotation_matrix(du, dv, dtau):
    u = du / np.linalg.norm(du)
    v = dv - np.dot(dv, u) * u
    v = v / np.linalg.norm(v)
    w = np.cross(u, v)
    return np.column_stack((u, v, w))

def find_nearest_neighbor_in_exemplar(srw_i, e, axis):
    # Standard exemplar search: find patch in e minimizing distance to srw_i
    # Not given in sources; implemented as standard patch matching [G]
    best_patch = None
    min_dist = np.inf
    h = srw_i.shape[0] // 2
    for y in range(h, e.shape[0] - h):
        for x in range(h, e.shape[1] - h):
            patch = e[y-h:y+h+1, x-h:x+h+1]
            dist = np.linalg.norm(srw_i - patch)
            if dist < min_dist:
                min_dist = dist
                best_patch = patch
    return best_patch
```

**Edge Cases and Pitfalls:**
*   **Clipping Orientation:** Textures may appear inconsistent if clipping planes are not aligned with the medial axis (e.g., stream of lines vs. circular blobs) [S1, unofficial]. The method constrains synthesis to directions perpendicular or parallel to the medial axis to maintain consistency [S1, unofficial].
*   **Color Drift:** If exemplar textures have different color palettes, the optimization may introduce colors not present in any exemplar [S1, unofficial]. Color transfer must be applied beforehand [S1, unofficial].
*   **Structural Continuity:** Random or sequential voxel growth fails to preserve structural features along the orientation field [S1, unofficial]. Synthesizing along computed streamlines solves this [S1, unofficial].
*   **2D vs 3D Rotation:** Rotating neighborhoods in 2D space (as in [CYZ*09]) causes misalignment [S1, unofficial]. 3D rotation using both $d_u$ and $d_v$ is necessary for continuity [S1, unofficial].

## Operating characteristics
*   **Complexity:** Memory and computation cost scales with the explicit computation and storage of a dense 3D voxel array covering the entire target model [S1, unofficial].
*   **Strengths:** Produces consistent, detailed, progressively changing solid textures from 2D exemplars; automatically computes 3D vector fields from model-based coordinates without manual user input; preserves structural continuity better than 2D rotation methods [S1, unofficial].
*   **Limitations:** High memory and computational cost due to dense voxel storage; requires pre-segmented models and m-reps; dependent on the quality of the 2D exemplar textures [S1, unofficial].
*   **When to Use:** Anatomic volume illustration where orientation, internal structure, and local properties need to be visualized, and high-resolution solid textures are required [S1, unofficial].
*   **When Not to Use:** Real-time applications where memory is constrained; scenes where automatic medial coordinate generation is not feasible or accurate [S1, unofficial].

## Background
The method was proposed by Kabul, Merck, Rosenman, and Pizer in 2010 [S1, unofficial]. It extends non-parametric exemplar-based techniques to support object-specific progressively changing textures [S1, unofficial]. It addresses limitations in prior methods by automatically computing the 3D vector field from model-based coordinates instead of requiring manual quasi-medial coordinate input, and by rotating neighborhoods in 3D space using both $d_u$ and $d_v$ to preserve structural continuity [S1, unofficial]. The method is used in medical volume illustration, particularly for visualizing anatomical structures like muscles (scm) and bones (mandible) in conjunction with CT data using the Model Guided Rendering (MGR) framework [S1, unofficial].

## Sources
[S1] Model-based Solid Texture Synthesis for Anatomic Volume Illustration, https://doi.org/10.2312/vcbm/vcbm10/133-140, fetched 2026-10-26 (unofficial)
