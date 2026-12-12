# Piecewise Linear Interpolation (Lookup Table)

Also called: Linear Spline, Piecewise Linear Transfer Function, Linear Interpolation between Control Points, Piecewise Linear Transfer Function Evaluation, 1D Transfer Function Control Point Interpolation

## Overview
Piecewise linear interpolation is the standard method for evaluating 1D transfer functions in volume rendering, mapping scalar data values to visual properties (color and opacity) by connecting control points with straight line segments [S1, S2, S4, S7, S8, unofficial]. It solves the problem of converting user-defined control points into a continuous mapping function that can be sampled efficiently during ray casting [S2, S4, S7, unofficial]. Unlike [Cubic Spline Transfer Function](1811-cubic-spline-transfer-function.md), which ensures $C^1$ continuity, this method prioritizes computational simplicity and predictable local control [S9, S10].

## How it works
**Inputs:**
- A set of $N$ control points $P = \{p_0, p_1, \dots, p_{N-1}\}$, where each $p_i = (pos_i, val_i)$ [G].
- For color transfer functions, $val_i$ is a 4D vector $(r, g, b, \alpha)$ or separate color and alpha points [S2, S7, unofficial].
- The control points must be sorted by $pos_i$ in ascending order [S6, S8, unofficial].
- A query scalar value $t$ from the volume data [G].

**Outputs:**
- A visual property value $v$ (scalar for opacity, vector for color) corresponding to $t$ [G].

**Data Structures:**
- **Control Point Array:** A contiguous array or list of structs/tuples [G].
  - `struct Point { float pos; float value; }` (for scalar/alpha) [G]
  - `struct ColorPoint { float pos; float r, g, b, a; }` (for color) [G]
- **Lookup Table (LUT):** An optional precomputed array of size $M$ (e.g., 256 or 1024) where index $i$ maps to value at $pos = i \cdot \text{step}$ [S1, S5, unofficial]. The LUT is filled by evaluating the piecewise linear function at each grid point [S1, unofficial].

**Algorithm Steps:**

1. **Validation and Sorting:** Ensure the control point array is not empty. If empty, return default value (e.g., 0.0 for opacity, black/transparent for color) [S2, unofficial]. Sort points by `pos` using a stable sort if user interaction allows reordering [S6, unofficial].
2. **Boundary Clamping:** Clamp $t$ to $[p_0.pos, p_{N-1}.pos]$ to handle out-of-bounds queries [S7, S8, unofficial].
3. **Interval Search:** Find the index $i$ such that $p_i.pos \le t < p_{i+1}.pos$.
   - **Method A (Binary Search):** Use binary search (e.g., `std::lower_bound` or custom `nearestn`) to find the largest $pos_i \le t$ [S8, unofficial]. Note: Binary search may return -1 if $t$ is below all points, requiring a guard [S8, unofficial].
   - **Method B (LUT Lookup):** If a LUT is used, compute index $idx = \lfloor t / \text{STEP} \rfloor$, clamp to $[0, M-2]$, and retrieve precomputed values [S5, unofficial].
4. **Linear Interpolation:**
   - Let $A = p_i.pos$, $B = p_{i+1}.pos$.
   - Let $V_1 = p_i.val$, $V_2 = p_{i+1}.val$.
   - Compute interpolation weight $\alpha$:
     $$ \alpha = \frac{t - A}{B - A} $$
   - Compute interpolated value $V$:
     $$ V = (1 - \alpha) V_1 + \alpha V_2 $$
   - For color, apply this formula independently to each channel (R, G, B) [S8, unofficial]. Alpha is interpolated similarly if stored in the same structure [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_piecewise_linear(points, t):
    """
    Evaluate a piecewise linear transfer function.
    points: List of tuples (pos, value), sorted by pos.
    t: Query scalar value.
    Returns: Interpolated value.
    """
    if not points:
        return 0.0  # [G] Default return for empty curve

    # Clamp t to valid range to prevent out-of-bounds access
    t = max(points[0][0], min(t, points[-1][0]))

    # Binary search for interval
    # Find largest index i such that points[i].pos <= t
    left, right = 0, len(points) - 1
    i = 0
    while left <= right:
        mid = (left + right) // 2
        if points[mid][0] <= t:
            i = mid
            left = mid + 1
        else:
            right = mid - 1

    # Retrieve interval endpoints
    p_left = points[i]
    p_right = points[i + 1]

    # Linear interpolation
    pos_left, val_left = p_left
    pos_right, val_right = p_right

    # Avoid division by zero if duplicate positions exist
    if pos_right == pos_left:
        return val_left

    alpha = (t - pos_left) / (pos_right - pos_left)
    return val_left * (1.0 - alpha) + val_right * alpha

def evaluate_color_curve(color_points, t):
    """
    Evaluate color transfer function.
    color_points: List of tuples (pos, r, g, b, a), sorted by pos.
    """
    if not color_points:
        return (0.0, 0.0, 0.0, 0.0)

    # Clamp t to valid range
    t = max(color_points[0][0], min(t, color_points[-1][0]))

    # Binary search
    left, right = 0, len(color_points) - 1
    i = 0
    while left <= right:
        mid = (left + right) // 2
        if color_points[mid][0] <= t:
            i = mid
            left = mid + 1
        else:
            right = mid - 1

    p_left = color_points[i]
    p_right = color_points[i + 1]

    pos_left = p_left[0]
    pos_right = p_right[0]

    if pos_right == pos_left:
        return p_left[1:]

    alpha = (t - pos_left) / (pos_right - pos_left)

    # Interpolate each channel
    r = p_left[1] * (1.0 - alpha) + p_right[1] * alpha
    g = p_left[2] * (1.0 - alpha) + p_right[2] * alpha
    b = p_left[3] * (1.0 - alpha) + p_right[3] * alpha
    a = p_left[4] * (1.0 - alpha) + p_right[4] * alpha

    return (r, g, b, a)
```

**Parameters:**
- **STEP:** If using a LUT, the resolution of precomputed values. A common value is 0.1f for a 1024-entry LUT covering [0, 100] or similar ranges [S5, unofficial].
- **Clamping:** Input values are typically clamped to the data range $[min, max]$ before evaluation [S7, unofficial].

**Edge Cases and Pitfalls:**
- **Duplicate Positions:** If $pos_i = pos_{i+1}$, division by zero occurs in weight calculation. The pseudocode guards against this by returning the left value [S7, S8, unofficial].
- **Unsorted Input:** User interaction may produce unsorted points. Sorting is required before evaluation [S6, unofficial].
- **Binary Search Bounds:** Standard binary search may return an index outside valid range if $t$ is out of bounds. Explicit clamping or boundary checks are necessary [S8, unofficial].
- **Ringing Artifacts:** Linear interpolation can introduce ringing artifacts on non-linear implicit functions compared to higher-order methods [S9].

## Subtopics

### [Transfer Function Control Point Management](2718-transfer-function-control-point-management.md)
Handles insertion, deletion, and sorting of control points to maintain a valid, sorted domain during interactive manipulation. It ensures topological correctness (no crossing points) before interpolation, operating on parametric control points rather than the discrete LUT values.

### [Blurring a Step Function](4383-blurring-a-step-function.md)
Convolution of a 1D step function with a rectangular pulse to yield a piecewise linear spline. It operates on input arrays `x` and `y` to smooth discrete step functions into continuous linear segments.

### [Step Function Resampling](7924-step-function-resampling.md)
Constructs inner and outer measures to resample a step function defined by endpoints $t_p$ and values $v_p$ into new intervals defined by endpoints $t$. It provides bounds or exact integrals for aggregating discrete step-function data.

### [Piecewise Linear Interpolation](16011-piecewise-linear-interpolation.md)
A general technique to evaluate a continuous curve defined by an AnimationCurve at arbitrary points using precomputed discrete values and linear interpolation. It serves as the foundational algorithm for this method.

### [Anchor-based Parameter Interpolation with Gating](18367-anchor-based-parameter-interpolation-with-gating.md)
Interpolates 3D Gaussian parameters between sparse anchors using power-law interpolation and opacity gating. It differs from standard piecewise linear interpolation by using non-linear exponents for precise temporal control over budget expansion in 3D Gaussian Splatting.

### Piecewise Hermite Transfer Function
A variant that allows independent control of color and opacity mappings with fewer control points. It uses a sharpness coefficient (0.0 to 1.0) to interpolate between linear mapping and piecewise constant solutions, and supports interactive adjustment of the midpoint location within each segment. It supports both HSV and RGB color bases [S10].

### Similarity-Based Isovalue Remapping
A nonlinear mapping function $MSV(x)$ that maps UI input $x \in [0, 1]$ to isovalues, ensuring uniform progression of visual change by accounting for isosurface similarity. It is monotonous with $MSV(0) = MLV(0)$ and $MSV(1) = MLV(1)$, where $MLV(x)$ is the linear mapping. It is piecewise constant but can be interpolated for continuous values [S11].

### Piecewise Linear Interpolation — Alpha Interpolation from Anchors
A specific application of piecewise linear interpolation for alpha values, interpolating between anchor points to determine opacity based on position relative to sorted anchors [S6, unofficial].

## Operating characteristics
- **Time Complexity:** $O(\log N)$ for binary search interval lookup, or $O(1)$ if using a precomputed LUT with direct indexing [S5, S8, unofficial].
- **Strengths:** Simple to implement, predictable behavior, and low memory overhead for control points [S1, S2, unofficial].
- **Limitations:** Discontinuous derivative at control points (kinks), potential ringing artifacts on complex data, and less smooth appearance than cubic splines [S9].
- **When to Use:** Real-time visualization, interactive exploration, and simple data distributions [S1, S4, unofficial].
- **When Not to Use:** When smooth gradients are critical and control points are sparse, or when higher-order continuity is required [S9, S10].

## Background
The piecewise linear transfer function is the most disseminated approach for implementing transfer functions in volume rendering, historically rooted in the use of Lookup Tables (LUTs) to discretize visual properties and scalar data values [S1, unofficial]. It was widely adopted in early volume rendering systems for computational fluid dynamics and medical imaging due to its simplicity and efficiency [S4, unofficial]. The method is implemented in various tools, including ParaView, which uses modified piecewise Hermite functions for better control with fewer points [S10], and Unity-based voxel engines that precompute spline values for performance [S5, unofficial].

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] GitThirteen/vis-magnus-2018, https://github.com/GitThirteen/vis-magnus-2018, fetched 2026-10-26 (unofficial)
[S3] pcarnah/flashdrr, https://github.com/pcarnah/flashdrr, fetched 2026-10-26 (unofficial)
[S4] [PDF] Volume Rendering for Computational Fluid Dynamics: Initial Results, https://www.nas.nasa.gov/assets/nas/pdf/techreports/1991/rnr-91-026.pdf, fetched 2026-10-26 (unofficial)
[S5] BloodyFish/UnityVoxelEngine, https://github.com/BloodyFish/UnityVoxelEngine, fetched 2026-10-27 (unofficial)
[S6] johanna-b/VisWeb, https://github.com/johanna-b/VisWeb, fetched 2026-10-27 (unofficial)
[S7] wilsonCernWq/TransferFunctionModule, https://github.com/wilsonCernWq/TransferFunctionModule, fetched 2026-10-27 (unofficial)
[S8] devangag558/parallel-3d-volume-rendering-mpi, https://github.com/devangag558/parallel-3d-volume-rendering-mpi, fetched 2026-10-27 (unofficial)
[S9] Accurate Isosurface Interpolation with Hermite Data, https://ieeexplore.ieee.org/document/7335492/, fetched 2026-11-05
[S10] PDF Parallel Unstructured Volume Rendering in ParaView, https://www.kennethmoreland.com/documents/ParallelVolRen.pdf, fetched 2026-10-27
[S11] Isosurface Similarity Maps, https://doi.org/10.1111/j.1467-8659.2009.01689.x, fetched 2026-10-27
