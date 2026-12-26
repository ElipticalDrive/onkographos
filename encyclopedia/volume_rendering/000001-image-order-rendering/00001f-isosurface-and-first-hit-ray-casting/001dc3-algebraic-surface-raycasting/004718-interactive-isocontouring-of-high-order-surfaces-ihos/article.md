# Interactive Isocontouring of High-Order Surfaces (iHOS)
Also called: iHOS

## Overview
iHOS is a GPU-based hybrid rendering method for the interactive visualization of isosurfaces defined by high-order multivariate polynomials, such as those arising from hp-adaptive finite element simulations [S1, book]. It solves the problem of achieving interactive frame rates for complex, high-degree scalar fields by dividing the workload between an object-space pre-processing phase and an image-space ray-casting phase [S1, book]. Unlike pure image-order ray casting, iHOS uses gradient-based seed projection in object space to generate initial surface samples, which significantly accelerates the subsequent root-finding in image space [S1, book]. It differs from mesh extraction methods by avoiding expensive per-isovalue pre-processing, performing its heuristic analysis only once per dataset [S1, book].

## How it works
The method operates on scalar fields defined by multivariate polynomials over a mesh of cells [S1, book]. The algorithm consists of two main phases: Object Space (pre-processing and sampling) and Image Space (ray casting and refinement) [S1, book].

### Inputs and Outputs
*   **Input:** A mesh $M$ composed of $N$ cells [S1, book]. Each cell contains a scalar field $s(x,y,z)$ defined by a polynomial [S1, book]. An isovalue $v_{iso}$ defining the surface $s(x,y,z) = v_{iso}$ [S1, book].
*   **Output:** A rasterized image of the isosurface [S1, book].

### Data Structures
*   **Interval Tree (CPU):** Stores the extrema (min/max) of the scalar field for each cell [S1, book].
*   **VBO_unproj (GPU):** Vertex Buffer Object storing unprojected seeds [S1, book]. Each seed is a 4D vector $(x, y, z, w)$, where $w$ stores the Finite-Time Lyapunov Exponent (FTLE) value [S1, book].
*   **VBO_quads (GPU):** Vertex Buffer Object storing the generated surface-tangent quadrilaterals (quads) [S1, book].
*   **BUBOs (GPU):** Bindable Uniform Buffer Objects [S1, book]. Due to size limits (typically 64KB), a separate BUBO is created for each cell, containing read-only polynomial coefficients, gradient data, and cell boundary information [S1, book].
*   **Cell List (CPU/GPU):** A list of cells containing the isovalue, sorted front-to-back (fast, inexact sort) to optimize early-z culling [S1, book].

### Polynomial Definition
The scalar field in reference space is defined as [S1, book]:
$$ P(x) = \sum_{i+j+k \le n} c_{ijk} x^i y^j z^k $$
where $i,j,k \in \mathbb{N}_0$, $n$ is the maximum polynomial order, $c_{ijk}$ are coefficients, and $x,y,z$ are reference space coordinates [S1, book].

### Phase 1: Object Space (Seed Projection and Quad Generation)
This phase generates an initial coarse sampling of the isosurface [S1, book].

1.  **Pre-processing Heuristic (One-time):** Analyze seed behavior along the gradient field using dynamical systems theory to adapt neighborhood sizes and reduce holes/overdraw [S1, book]. This pre-computation is executed only once for the entire dataset and does not depend on a specific isovalue [S1, book].
2.  **Seed Placement:** Place $n_s$ seeds uniformly distributed inside each cell [S1, book].
3.  **Gradient Projection:** Project each seed onto the isosurface along the gradient field $\nabla s$ [S1, book]. This involves numerical integration and Newton-Raphson steps [S1, book]. Seeds that fail to converge are discarded [S1, book]. The FTLE value is computed for successful seeds and stored in the $w$ coordinate of `VBO_unproj` [S1, book].
4.  **Quad Generation:** For each projected seed, generate a surface-tangent, seed-centered quadrilateral (quad) covering the neighborhood of the seed [S1, book]. Quad size is scaled by the FTLE value [S1, book]. **Neighbor Exclusion:** To prevent overly conservative quad sizes due to disjoint surfaces, neighbors are excluded if the minimum angle $a_{min}$ between the segment to the neighbor and the gradient exceeds a threshold (typically 0.5) [S1, book]:
    $$ a_{min} = \max_{t \in [0,1]} \frac{|s_n \cdot \nabla s(x + t s_n)|}{||s_n|| \, ||\nabla s(x + t s_n)||} $$
    where $s_n$ is the segment from the seed $x$ to neighbor $n$ [S1, book].
5.  **Transform Feedback:** Record the generated quads into `VBO_quads` [S1, book].

### Phase 2: Image Space (Ray Casting and Refinement)
This phase refines the isosurface representation using the quads from Phase 1 [S1, book].

1.  **Cell Selection and Sorting:** Select cells containing the isovalue using the interval tree [S1, book]. Insert them into a list and sort front-to-back [S1, book].
2.  **Rasterization:** Rasterize the quads in `VBO_quads` [S1, book]. The vertex shader redirects quad vertices to rasterization [S1, book]. The fragment shader receives fragment positions corresponding to the initial samples [S1, book].
3.  **Ray Casting and Root Finding:** For each fragment, perform ray casting starting from the fragment position to refine the root location [S1, book]. Use Newton-Raphson iterations to find the intersection with the isosurface [S1, book]. **Depth Handling:** Successfully projected fragments are shaded at the new position, but the **depth coordinate is NOT updated** in the depth buffer [S1, book]. This allows the use of the early-z test to cull occluded fragments, significantly improving performance [S1, book].
4.  **Noise Reduction:** Compare the angles of the polynomial gradient vectors at the fragment position before and after projection [S1, book]. If the angle difference exceeds a threshold, discard the fragment (assumed jump to another surface) [S1, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
NS = 1000  # Initial seeds per cell (small dataset) or 512 (large)
NI = 50    # Integration steps
NN1 = 10   # NR steps in Phase 1
EPS1 = 1e-3 # Error threshold Phase 1
NN2 = 3    # NR steps in Phase 2
EPS2 = 1e-4 # Error threshold Phase 2
SQ = 1.0   # Quad size scale factor
THRESHOLD_ANGLE = 0.5 # Neighbor exclusion threshold
STEP_SIZE = 0.01 # Fixed integration step size [G]

class IntervalTree:
    def __init__(self): self.intervals = []
    def add(self, cell_min, cell_max): self.intervals.append((cell_min, cell_max))
    def contains(self, isovalue):
        for cmin, cmax in self.intervals:
            if cmin <= isovalue <= cmax: return True
        return False

class Cell:
    def __init__(self, id, coeffs, grad_data, boundary, min_val, max_val):
        self.id = id
        self.coeffs = coeffs
        self.grad_data = grad_data
        self.boundary = boundary
        self.min_val = min_val
        self.max_val = max_val
        self.degree = len(coeffs)

class Seed:
    def __init__(self, x, y, z): self.xyz = (x, y, z)
    def copy(self): return Seed(self.xyz[0], self.xyz[1], self.xyz[2])

class Quad:
    def __init__(self, center, v1, v2, v3, v4): self.vertices = [center, v1, v2, v3, v4]

def norm(v): return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def evaluate_polynomial(coeffs, x, y, z):
    val = 0.0
    for i, j, k, c in coeffs:
        val += c * (x**i) * (y**j) * (z**k)
    return val

def evaluate_gradient(coeffs, x, y, z):
    dx, dy, dz = 0.0, 0.0, 0.0
    for i, j, k, c in coeffs:
        if i > 0: dx += i * c * (x**(i-1)) * (y**j) * (z**k)
        if j > 0: dy += j * c * (x**i) * (y**(j-1)) * (z**k)
        if k > 0: dz += k * c * (x**i) * (y**j) * (z**(k-1))
    return (dx, dy, dz)

def compute_ftle(seed_start, seed_end):
    dx = seed_end.xyz[0] - seed_start.xyz[0]
    dy = seed_end.xyz[1] - seed_start.xyz[1]
    dz = seed_end.xyz[2] - seed_start.xyz[2]
    return (dx**2 + dy**2 + dz**2)**0.5

def project_seed(seed, coeffs, isovalue):
    current_pos = seed.copy()
    for i in range(NI):
        grad = evaluate_gradient(coeffs, *current_pos.xyz)
        if norm(grad) == 0: return None
        current_pos.xyz = (current_pos.xyz[0] + grad[0]*STEP_SIZE,
                           current_pos.xyz[1] + grad[1]*STEP_SIZE,
                           current_pos.xyz[2] + grad[2]*STEP_SIZE)
        for j in range(NN1):
            val = evaluate_polynomial(coeffs, *current_pos.xyz) - isovalue
            grad = evaluate_gradient(coeffs, *current_pos.xyz)
            if norm(grad) == 0: break
            current_pos.xyz = (current_pos.xyz[0] - val*grad[0]/norm(grad)**2,
                               current_pos.xyz[1] - val*grad[1]/norm(grad)**2,
                               current_pos.xyz[2] - val*grad[2]/norm(grad)**2)
            if abs(val) < EPS1: break
        if abs(evaluate_polynomial(coeffs, *current_pos.xyz) - isovalue) < EPS1:
            ftle = compute_ftle(seed, current_pos)
            return (current_pos, ftle)
    return None

def generate_quad(seed_pos, ftle, coeffs):
    grad = evaluate_gradient(coeffs, *seed_pos.xyz)
    v1 = (-grad[1], grad[0], 0.0)
    v2 = (0.0, -grad[2], grad[1])
    scale = SQ * ftle
    v1 = (v1[0]*scale, v1[1]*scale, v1[2]*scale)
    v2 = (v2[0]*scale, v2[1]*scale, v2[2]*scale)
    return Quad(seed_pos.xyz,
                (seed_pos.xyz[0]+v1[0], seed_pos.xyz[1]+v1[1], seed_pos.xyz[2]+v1[2]),
                (seed_pos.xyz[0]+v1[0]+v2[0], seed_pos.xyz[1]+v1[1]+v2[1], seed_pos.xyz[2]+v1[2]+v2[2]),
                (seed_pos.xyz[0]+v2[0], seed_pos.xyz[1]+v2[1], seed_pos.xyz[2]+v2[2]),
                (seed_pos.xyz[0]-v1[0], seed_pos.xyz[1]-v1[1], seed_pos.xyz[2]-v1[2]))

def ray_cast_refine(fragment_pos, coeffs, isovalue):
    current_pos = fragment_pos
    for i in range(NN2):
        val = evaluate_polynomial(coeffs, *current_pos) - isovalue
        grad = evaluate_gradient(coeffs, *current_pos)
        if norm(grad) == 0: return None
        current_pos = (current_pos[0] - val*grad[0]/norm(grad)**2,
                       current_pos[1] - val*grad[1]/norm(grad)**2,
                       current_pos[2] - val*grad[2]/norm(grad)**2)
        if abs(val) < EPS2: break
    return current_pos

def check_surface_continuity(old_grad, new_grad):
    dot = old_grad[0]*new_grad[0] + old_grad[1]*new_grad[1] + old_grad[2]*new_grad[2]
    cos_angle = dot / (norm(old_grad) * norm(new_grad))
    angle_diff = abs(cos_angle)
    return angle_diff < THRESHOLD_ANGLE

def shade(pos, framebuffer):
    framebuffer.append(pos)

def render(mesh, isovalue, interval_tree, framebuffer):
    # 1. Pre-processing (One-time, not repeated for isovalue change)
    # Analyze gradient field dynamics to optimize quad sizing heuristic [S1, book]

    # 2. Phase 1: Object Space
    vbo_unproj = []
    for cell in mesh.cells:
        if not interval_tree.contains(isovalue): continue
        seeds = []
        for _ in range(NS):
            seeds.append(Seed(0.0, 0.0, 0.0)) # Placeholder for uniform distribution [G]
        for seed in seeds:
            projected = project_seed(seed, cell.coeffs, isovalue)
            if projected:
                vbo_unproj.append(projected)

    vbo_quads = []
    for seed_pos, ftle in vbo_unproj:
        quad = generate_quad(seed_pos, ftle, cell.coeffs)
        vbo_quads.append(quad)

    # 3. Phase 2: Image Space
    active_cells = [c for c in mesh.cells if interval_tree.contains(isovalue)]
    active_cells.sort_front_to_back() # Fast, inexact sort [S1, book]

    for cell in active_cells:
        for quad in vbo_quads:
            for fragment_pos in quad.vertices:
                old_grad = evaluate_gradient(cell.coeffs, *fragment_pos)
                new_pos = ray_cast_refine(fragment_pos, cell.coeffs, isovalue)
                if new_pos is None: continue
                new_grad = evaluate_gradient(cell.coeffs, *new_pos)
                if check_surface_continuity(old_grad, new_grad):
                    shade(new_pos, framebuffer)
                    # Do NOT update depth buffer [S1, book]
```

### Parameters
*   **Isovalue:** Triggers Phase 1 re-execution [S1, book].
*   **$n_s$:** Initial seeds per cell. Typical: $10^3$ (small) or $8^3$ (large) [S1, book].
*   **$n_i$:** Integration steps. Typical: 50 [S1, book].
*   **$n_{N1}$:** Newton-Raphson steps in Phase 1. Typical: 10 [S1, book].
*   **$\epsilon_1$:** Error threshold Phase 1. Typical: $10^{-3}$ [S1, book].
*   **$n_{N2}$:** Newton-Raphson steps in Phase 2. Typical: 3 [S1, book].
*   **$s_q$:** Quad size scale factor. Typical: 0.5 to 1.25 [S1, book].
*   **$\epsilon_2$:** Error threshold Phase 2. Typical: $10^{-4}$ [S1, book].
*   **Neighbor exclusion threshold:** Typically 0.5 [S1, book].

### Edge Cases and Pitfalls
*   **Holes and Overdraw:** Caused by the density of coarse samples resulting from projection [S1, book]. Mitigated by the FTLE-based heuristic and neighbor exclusion [S1, book].
*   **Shader Loop Unrolling:** General polynomial evaluation requires loops that cannot be unrolled [S1, book]. Solution: Maintain separate shader versions for each polynomial degree [S1, book].
*   **Thread Synchronization:** Dynamic iteration counts hinder synchronization [S1, book]. Solution: Keep integration and NR iterations static [S1, book].
*   **Noise from Early-Z:** A closer fragment projecting to a far surface can cause visual artifacts [S1, book]. Mitigated by gradient angle comparison [S1, book].
*   **FTLE Conservatism:** FTLE may consider distances between seeds on disjoint surfaces, leading to overly large quads [S1, book]. Mitigated by the neighbor exclusion test [S1, book].

## Subtopics

### [Object Space Sampling via Gradient Integration and Directional Newton-Raphson](11984-object-space-sampling-via-gradient-integration-and-direction.md)
A two-step process for finding isosurface points in polynomial data. It uses gradient integration to guide seeds to the surface, ensuring reliable convergence for subsequent Newton-Raphson steps. Choose this when standard image-order ray casting fails due to poor initial guesses.

### [Direct Isosurface Visualization of Hex-Based High-Order Geometry](24368-direct-isosurface-visualization-of-hex-based-high-order-geom.md)
A robust algorithm for visualizing isosurfaces in high-order hexahedral grids (NURBS, B-splines). It handles multiple entry/exit points and guarantees pixel accuracy. Choose this for view-independent transparency and complex curvilinear geometries where ray-based methods fail.

## Operating characteristics
*   **Time Complexity:** Pre-processing is $O(1)$ with respect to isovalue changes (executed once per dataset) [S1, book]. Rendering cost does not grow linearly with the number of cells due to early-z culling and front-to-back ordering [S1, book].
*   **Memory Complexity:** Depends on the number of cells and seeds [S1, book]. BUBOs are limited to ~64KB per cell [S1, book].
*   **Performance:** Designed for GPU parallelism [S1, book].
    *   Small dataset (119 cells, deg 5-6): 45 fps ($s_q=0.75$), 39 fps ($s_q=1.0$), 29 fps ($s_q=1.25$) on GeForce 8800 GTX [S1, book].
    *   Large dataset (34,535 cells, deg 3): 21 fps ($s_q=0.5$), 14 fps ($s_q=0.75$), 12.5 fps ($s_q=1.0$) [S1, book].
    *   Culling efficiency: ~7-9% of cells processed [S1, book].
    *   Recomputation time for isovalue change: < 2 seconds total, < 1 second for seed projection (small dataset) [S1, book].
*   **Strengths:** Interactive frame rates for high-order data; no per-isovalue mesh extraction; handles unstructured meshes; efficient GPU mapping [S1, book].
*   **Limitations:** Approximate results (no error bounds like inclusion arithmetic); noise artifacts possible; conservative quad sizing if heuristic fails; requires static iteration counts for synchronization [S1, book].
*   **When to use:** Interactive exploration of high-order finite element data where speed is prioritized over strict error bounds [S1, book].
*   **When not to use:** The method is designed as a previewing system and does not focus on high accuracy or guaranteed error bounds [S1, book].

## Background
iHOS was introduced by C. Pagot, J. Vollrath, F. Sadlo, D. Weiskopf, T. Ertl, and J.L.D. Comba [S1, book]. It addresses the limitations of existing isocontouring techniques for high-order data (e.g., hp-adaptive finite elements) which typically do not support interactive exploration [S1, book]. The method is a two-phase hybrid rendering algorithm that divides the workload between object-space pre-processing and image-space rendering [S1, book]. It was designed to efficiently map to parallel GPU architectures without relying on inter-element connectivity [S1, book].

## Sources
[S1] Interactive Isocontouring of High-Order Surfaces, https://doi.org/10.4230/dfu.vol2.sciviz.2011.276, fetched 2026-10-29 (book)
