# LinPrim Population Control
Also called: Adaptive Population Control, LinPrim-MCMC
## Overview
LinPrim Population Control manages the density of linear primitives (octahedra and tetrahedra) during differentiable volume rendering optimization by pruning, cloning, and splitting primitives to adapt to scene complexity [S1]. It differs from standard 3D Gaussian Splatting by redefining primitive size metrics to accommodate non-spherical kernels and adjusting sampling distributions to respect the anisotropic geometry of linear primitives [S1].
## How it works
### Inputs and Outputs
**Inputs:**
- Current set of primitives $\mathcal{P}$, each with position $\mathbf{p}$, color $\mathbf{c}$, distances to corners $\mathbf{d}$, rotation quaternion $\mathbf{q}$, view-space positional gradient $\nabla_{\mathbf{p}}$, and opacity $\alpha$ [S1].
- View matrices for known views [S1].
- Scene extent bounds [S1].

**Outputs:**
- Updated set of primitives $\mathcal{P}'$ with modified count, positions, and sizes [S1].

### Data Structures
Each primitive stores:
- `position`: 3D vector $\mathbf{p} \in \mathbb{R}^3$ [S1].
- `color`: 3D vector $\mathbf{c} \in \mathbb{R}^3$ [S1].
- `distances`: Array of distances to corner vertices. For octahedra, 3 values (along axes); for tetrahedra, 4 values (to vertices) [S1].
- `rotation`: Quaternion $\mathbf{q} \in \mathbb{R}^4$ [S1].
- `gradient_momentum`: Optimizer momentum state, reset to zero on clone [S1].
- `gradient`: 3D view-space positional gradient vector [S1].
- `opacity`: Scalar transparency value [S1].
- `type`: Enum (OCTAHEDRON, TETRAHEDRON) [S1].

### Steps

#### 1. Pruning
Remove primitives that fail fidelity or efficiency criteria [S1].

**Size Definition:**
- For **Octahedra**: Size $S_{oct} = 2 \cdot \max(\mathbf{d})$, where $\mathbf{d}$ are the distances along the principal axes [S1].
- For **Tetrahedra**: Size $S_{tet} \approx \sqrt{2} \cdot d_{max}$, where $d_{max}$ is the distance to the furthest corner vertex [S1].

**Criteria:**
A primitive is pruned if:
1. Opacity is below a threshold [S1].
2. Size exceeds a fraction of the scene extent [S1].
3. Screen-space area exceeds a threshold [S1].
(Specific threshold values are not given in the sources. [S1])

#### 2. Initialization (One-time or Reset)
Initialize primitives from Structure-from-Motion (SfM) points [S1]:
1. For each SfM point $\mathbf{p}_i$ with color $\mathbf{c}_i$:
   - Find distance to closest SfM neighbor $d_{min}$ [S1].
   - Set initial distances $\mathbf{d} = d_{min}$ for all corners [S1].
   - Set rotation $\mathbf{q}$ to a uniformly random quaternion [S1].
   - Set position $\mathbf{p} = \mathbf{p}_i$ [S1].

#### 3. Cloning and Splitting
Select primitives with large view-space positional gradients $\|\nabla_{\mathbf{p}}\|$ [S1]. (Gradient threshold is not given in the sources. [S1])

**Cloning (for small primitives):**
1. Create new primitive with identical features: $\mathbf{p}_{new} = \mathbf{p}$, $\mathbf{c}_{new} = \mathbf{c}$, $\mathbf{d}_{new} = \mathbf{d}$, $\mathbf{q}_{new} = \mathbf{q}$ [S1].
2. Reset gradient momentum to zero [S1].

**Splitting (for large primitives):**
1. Create two new primitives with smaller sizes [S1].
2. Sample positions from a PDF based on the original primitive's geometry [S1].

**Sampling Logic:**
- **Octahedra:**
  - Standard deviations $\sigma_i = d_i$ (corresponding distance for each axis) [S1].
  - Sample offset $\Delta \mathbf{p} \sim \mathcal{N}(\mathbf{0}, \text{diag}(\sigma^2))$ [S1].
  - Apply rotation afterwards to spread primitives along longer dimensions [S1].
- **Tetrahedra:**
  - Set $\sigma = \frac{1}{2} \max(\mathbf{d})$ for all dimensions [S1].
  - Sample offset $\Delta \mathbf{p} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$ [S1].
  - Apply rotation afterwards [S1].

#### 4. LinPrim-MCMC (Optional Advanced Control)
Adapt GS-MCMC population control by treating primitives as equivalent Gaussians [S1].
1. Scale octahedron distances: $\mathbf{d}' = \mathbf{d} / 2.6$ [S1].
2. Use $\mathbf{d}'$ as Gaussian standard deviations for MCMC sampling [S1].
3. Perform MCMC steps to draw samples from the scene distribution, allowing precise control over final population size [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import copy as std_copy

def quat_to_rot_mat(q):
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix [G]."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)]
    ])

def calculate_screen_area(prim, view_matrix):
    """Estimate screen-space area from camera projection [G].
    Not given in the sources. Standard perspective projection used."""
    # Placeholder for standard projection logic
    return 0.0

def initialize_primitives(sfm_points):
    """Initialize primitives from SfM points [S1]."""
    primitives = []
    for i, (p, c) in enumerate(sfm_points):
        # Find distance to closest SfM neighbor
        dists = [np.linalg.norm(p - sfm_points[j][0]) for j in range(len(sfm_points)) if j != i]
        d_min = min(dists) if dists else 0.1
        # Uniformly random quaternion
        q = np.random.dirichlet(np.ones(4))
        q = q / np.linalg.norm(q)
        prim = {
            'position': p.copy(),
            'color': c.copy(),
            'distances': [d_min] * (4 if i % 2 == 0 else 3), # Placeholder type assignment
            'rotation': q,
            'gradient_momentum': np.zeros(3),
            'gradient': np.zeros(3),
            'opacity': 0.0,
            'type': 'OCTAHEDRON' if i % 2 == 0 else 'TETRAHEDRON'
        }
        primitives.append(prim)
    return primitives

def clone_primitive(prim):
    """Deep copy primitive fields and reset momentum."""
    new = std_copy.deepcopy(prim)
    new['gradient_momentum'] = np.zeros(3)
    return new

def prune_primitives(primitives, view_matrix, scene_extent, opacity_thresh, size_frac, screen_thresh):
    """Remove primitives based on opacity, size, and screen space [S1]."""
    to_remove = []
    for i, prim in enumerate(primitives):
        if prim['opacity'] < opacity_thresh:
            to_remove.append(i)
            continue
        if prim['type'] == 'OCTAHEDRON':
            size = 2.0 * np.max(prim['distances'])
        elif prim['type'] == 'TETRAHEDRON':
            size = np.sqrt(2.0) * np.max(prim['distances'])
        else:
            size = 0.0
        if size > size_frac * scene_extent:
            to_remove.append(i)
            continue
        if calculate_screen_area(prim, view_matrix) > screen_thresh:
            to_remove.append(i)
    for i in reversed(to_remove):
        primitives.pop(i)
    return primitives

def clone_and_split(primitives, grad_thresh, scene_extent, size_frac):
    """Clone small primitives with high gradients, split large ones [S1]."""
    new_primitives = []
    for prim in primitives:
        grad_norm = np.linalg.norm(prim['gradient'])
        if grad_norm > grad_thresh:
            if prim['type'] == 'OCTAHEDRON':
                size = 2.0 * np.max(prim['distances'])
            else:
                size = np.sqrt(2.0) * np.max(prim['distances'])
            if size < size_frac * scene_extent:
                new_primitives.append(clone_primitive(prim))
            else:
                pos_a, pos_b = sample_split_positions(prim)
                new_a = clone_primitive(prim)
                new_a['position'] = pos_a
                new_a['distances'] = [d * 0.5 for d in prim['distances']]
                new_b = clone_primitive(prim)
                new_b['position'] = pos_b
                new_b['distances'] = [d * 0.5 for d in prim['distances']]
                new_primitives.extend([new_a, new_b])
        else:
            new_primitives.append(prim)
    return new_primitives

def sample_split_positions(prim):
    """Sample positions for splitting based on primitive type [S1]."""
    R = quat_to_rot_mat(prim['rotation'])
    if prim['type'] == 'OCTAHEDRON':
        sigma = np.array(prim['distances'])
        delta = np.random.normal(0, sigma)
        pos_offset = R @ delta
    elif prim['type'] == 'TETRAHEDRON':
        max_d = np.max(prim['distances'])
        sigma = 0.5 * max_d
        delta = np.random.normal(0, sigma, 3)
        pos_offset = R @ delta
    else:
        pos_offset = np.zeros(3)
    pos_a = prim['position'] + pos_offset
    pos_b = prim['position'] - pos_offset
    return pos_a, pos_b

def linprim_mcmc_step(primitives, scale_factor=2.6):
    """Apply LinPrim-MCMC adjustments [S1]."""
    for prim in primitives:
        if prim['type'] == 'OCTAHEDRON':
            prim['distances_scaled'] = [d / scale_factor for d in prim['distances']]
    # MCMC sampling logic relies on external GS-MCMC implementation [S1]
```

### Parameters
- Opacity threshold: Not given in the sources. [S1]
- Screen-space area threshold: Not given in the sources. [S1]
- Scene extent fraction: Not given in the sources. [S1]
- Gradient threshold: Not given in the sources. [S1]
- `scale_factor` (LinPrim-MCMC): 2.6 [S1]
- `scene_extent`: Bounding box diagonal or max dimension of the scene [S1]

### Edge Cases and Pitfalls
- **Tetrahedron Splitting:** Non-trivial to sample along principal axes due to lack of symmetry; use isotropic scaling with $\sigma = \frac{1}{2} \max(\mathbf{d})$ [S1].
- **Octahedron Anisotropy:** Must sample along local axes before rotating to spread along longer dimensions [S1].
- **Momentum Reset:** Cloned primitives must reset gradient momentum to avoid biased updates [S1].
- **Magnitude Mismatch:** Direct use of octahedron distances as Gaussian standard deviations is invalid; scaling by 2.6 is required for MCMC compatibility [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S1]
- **Memory Complexity:** Not given in the sources. [S1]
- **Performance:** Efficiently adapts to scene detail; prevents over-rendering in uniform regions and under-rendering in complex areas [S1].
- **Strengths:** Compatible with 3DGS advancements (e.g., MCMC); handles non-spherical primitives correctly [S1].
- **Limitations:** Requires careful tuning of size thresholds [S1].
- **When to Use:** When optimizing linear primitives for novel views or high-fidelity reconstruction where fixed initialization is insufficient [S1].

## Background
LinPrim Population Control originates from the LinPrim paper (2025), which adapts 3D Gaussian Splatting techniques to linear primitives (octahedra and tetrahedra) [S1]. It addresses the need for dynamic population management in differentiable volumetric rendering with non-Gaussian kernels [S1]. The method implements a population control technique from GS-MCMC, while noting that a related concept called Distribution Alignment was explored in Beyond Gaussians [S1].

## Sources
[S1] LinPrim: Linear Primitives for Differentiable Volumetric Rendering, https://arxiv.org/abs/2501.16312, fetched 2026-10-26
