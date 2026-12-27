# Ray Slope AABB Test

Also called: Ray Slope Method, Slope-based Ray/AABB Intersection

## Overview
The Ray Slope AABB Test is a division-free method for determining whether a ray intersects an Axis-Aligned Bounding Box (AABB) by projecting the ray and box onto the three coordinate planes ($xy$, $yz$, $xz$) and performing independent 2D slope comparisons [S1, unofficial]. Unlike the parent [Slab-based AABB Intersection](19515-slab-based-aabb-intersection.md), which computes entry and exit distances using reciprocal directions, this method precomputes ray slopes and constant terms to reject rays via simple multiplications and additions, avoiding divisions entirely during the overlap test [S1, unofficial]. It is designed for speed, offering up to 18% performance improvement over standard slab methods in specific architectures, though it requires more memory per ray to store precomputed values [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray defined by origin $\mathbf{o} = (o_x, o_y, o_z)$ and direction $\mathbf{d} = (d_x, d_y, d_z)$; AABB defined by minimum corner $\mathbf{b}_{min} = (x_0, y_0, z_0)$ and maximum corner $\mathbf{b}_{max} = (x_1, y_1, z_1)$, where $x_0 \le x_1$, $y_0 \le y_1$, $z_0 \le z_1$ [S1, unofficial].
*   **Output:** Boolean indicating intersection; optional intersection distance $t$ (requires additional computation) [S1, unofficial].

**Data Structures:**
The ray structure must store the following fields to support the precomputation and test:
*   `o_x, o_y, o_z`: Origin components [S1, unofficial].
*   `d_x, d_y, d_z`: Direction components [S1, unofficial].
*   `inv_d_x, inv_d_y, inv_d_z`: Inverse direction components ($1/d_x$, etc.), used if distance calculation is required [S1, unofficial].
*   `s_xy, s_yx, s_zy, s_yz, s_xz, s_zx`: Precomputed slopes [S1, unofficial].
*   `c_xy, c_yx, c_zy, c_yz, c_xz, c_zx`: Precomputed constant terms [S1, unofficial].

**Precomputation (Ray Spawn):**
When a ray is created, the following values are computed [S1, unofficial]. This step involves divisions, but they are done once per ray, not per intersection test [S1, unofficial].

1.  **Inverse Directions:**
    $$ \text{inv\_d}_i = \frac{1}{d_i}, \quad i \in \{x, y, z\} $$
    [G] If $d_i = 0$, `inv_d_i` should be set to $\pm \infty$ or a large sentinel value, but the slope logic below handles zero-direction cases via simplification or special checks.

2.  **Slopes:**
    $$ s_{xy} = \frac{d_y}{d_x}, \quad s_{yx} = \frac{d_x}{d_y} $$
    $$ s_{zy} = \frac{d_y}{d_z}, \quad s_{yz} = \frac{d_z}{d_y} $$
    $$ s_{xz} = \frac{d_x}{d_z}, \quad s_{zx} = \frac{d_z}{d_x} $$

3.  **Constants:**
    $$ c_{xy} = o_y - s_{xy} \cdot o_x, \quad c_{yx} = o_x - s_{yx} \cdot o_y $$
    $$ c_{zy} = o_y - s_{zy} \cdot o_z, \quad c_{yz} = o_z - s_{yz} \cdot o_y $$
    $$ c_{xz} = o_z - s_{xz} \cdot o_x, \quad c_{zx} = o_x - s_{zx} \cdot o_z $$

**Ray Classification:**
The direction vector $\mathbf{d}$ is classified into one of 26 non-degenerate classes based on the signs of its components: Positive (P), Negative (M), or Zero (O) [S1, unofficial]. The class OOO is degenerate and excluded [S1, unofficial]. The test logic varies by class [S1, unofficial]. The following describes the **P P P** class ($d_x > 0, d_y > 0, d_z > 0$), which is the primary example provided in the source [S1, unofficial].

**Intersection Test (P P P Class):**
For a ray in the P P P class, the test proceeds in two stages:

1.  **Origin Extent Check:**
    If the ray origin is outside the positive extents of the AABB, the ray misses [S1, unofficial].
    $$ \text{if } o_x > x_1 \text{ OR } o_y > y_1 \text{ OR } o_z > z_1 \text{, return MISS} $$

2.  **2D Slope Comparisons:**
    The ray is projected onto the $xy$, $yz$, and $xz$ planes [S1, unofficial]. If the ray misses the box in *any* of these 2D projections, it misses in 3D [S1, unofficial]. The conditions are derived from the line equation $y = s \cdot x + c$ [S1, unofficial].
    
    *   **xy-plane miss:**
        $$ s_{xy} \cdot x_1 - y_0 + c_{xy} < 0 $$
    *   **yz-plane miss:**
        $$ s_{yz} \cdot y_1 - z_0 + c_{yz} < 0 $$
    *   **xz-plane miss:**
        $$ s_{xz} \cdot x_1 - z_0 + c_{xz} < 0 $$
    
    Additionally, the source code lists checks for the "reverse" slopes ($s_{yx}, s_{zy}, s_{zx}$) against the *minimum* bounds ($x_0, y_0, z_0$) [S1, unofficial]. These correspond to checking if the ray passes "below" or "left" of the box in the respective projections relative to the minimum corner [S1, unofficial].
    
    *   **yx-plane miss:**
        $$ s_{yx} \cdot y_1 - x_0 + c_{yx} < 0 $$
    *   **zy-plane miss:**
        $$ s_{zy} \cdot z_1 - y_0 + c_{zy} < 0 $$
    *   **zx-plane miss:**
        $$ s_{zx} \cdot z_1 - x_0 + c_{zx} < 0 $$

    If **any** of these six conditions are true, the ray misses the AABB [S1, unofficial]. If none are true, the ray intersects (or touches) the AABB [S1, unofficial].

**Intersection Distance (Optional):**
The slope test only determines overlap [S1, unofficial]. If the distance $t$ is required, it is computed *after* a successful overlap test [S1, unofficial]. For the P P P class, the intersection occurs at the face with the largest $t$ value among the three faces defined by the maximum bounds ($x_1, y_1, z_1$) [S1, unofficial].
$$ t_x = (x_1 - o_x) \cdot \text{inv\_d}_x $$
$$ t_y = (y_1 - o_y) \cdot \text{inv\_d}_y $$
$$ t_z = (z_1 - o_z) \cdot \text{inv\_d}_z $$
$$ t = \max(t_x, t_y, t_z) $$
[G] For other ray classes (e.g., M P P), the faces tested for distance calculation change to correspond to the direction signs (e.g., using $x_0$ if $d_x < 0$).

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_slope_aabb_intersect_ppp(o, d, bmin, bmax):
    """
    Tests intersection for a ray with strictly positive direction components (P P P).
    o: (ox, oy, oz)
    d: (dx, dy, dz) where dx, dy, dz > 0
    bmin: (x0, y0, z0)
    bmax: (x1, y1, z1)
    """
    ox, oy, oz = o
    dx, dy, dz = d
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax

    # 1. Precompute slopes and constants
    # Note: In a real implementation, these are precomputed at ray spawn per [S1, unofficial].
    # Here we compute them for clarity.
    s_xy = dy / dx
    s_yx = dx / dy
    s_zy = dy / dz
    s_yz = dz / dy
    s_xz = dx / dz
    s_zx = dz / dx

    c_xy = oy - s_xy * ox
    c_yx = ox - s_yx * oy
    c_zy = oy - s_zy * oz
    c_yz = oz - s_yz * oy
    c_xz = oz - s_xz * ox
    c_zx = ox - s_zx * oz

    # 2. Origin Extent Check
    if ox > x1 or oy > y1 or oz > z1:
        return False, None

    # 3. 2D Slope Comparisons
    # xy-plane
    if s_xy * x1 - y0 + c_xy < 0:
        return False, None
    
    # yx-plane
    if s_yx * y1 - x0 + c_yx < 0:
        return False, None

    # yz-plane
    if s_yz * y1 - z0 + c_yz < 0:
        return False, None

    # zy-plane
    if s_zy * z1 - y0 + c_zy < 0:
        return False, None

    # xz-plane
    if s_xz * x1 - z0 + c_xz < 0:
        return False, None

    # zx-plane
    if s_zx * z1 - x0 + c_zx < 0:
        return False, None

    # 4. Intersection Confirmed
    # Optional: Compute distance
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dz = 1.0 / dz
    
    t_x = (x1 - ox) * inv_dx
    t_y = (y1 - oy) * inv_dy
    t_z = (z1 - oz) * inv_dz
    
    t = max(t_x, t_y, t_z)
    
    return True, t
```

**Edge Cases and Pitfalls:**
*   **Zero Direction Components:** If any component of $\mathbf{d}$ is 0.0, the slope calculations involve division by zero [S1, unofficial]. The source states that the code must be simplified: if $d_x=0$, check if $o_x$ is between $x_0$ and $x_1$ [S1, unofficial]. If two components are 0, test by simple comparisons between origin and AABB extents [S1, unofficial].
*   **Negative Zero (-0.0):** IEEE arithmetic can cause incorrect results if a direction component is exactly $-0.0$ [S1, unofficial]. For example, if $d_x = -0$, $s_{xy}$ becomes $-\infty$ and $c_{xy}$ becomes $-\infty$ [S1, unofficial]. The condition $s_{xy} \cdot x_1 - y_0 + c_{xy} < 0$ may evaluate to true (miss) even if the ray hits the AABB (e.g., origin inside box) [S1, unofficial]. This is a known bug in the naive implementation described in [S1, unofficial].
*   **Distance Calculation:** The method as described is division-free for the *overlap test* only [S1, unofficial]. If distance is needed, divisions (or precomputed inverses) are required [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The overlap test is $O(1)$ with a fixed number of multiplications, additions, and comparisons [S1, unofficial]. It avoids divisions during the test phase, which can be expensive on some hardware [S1, unofficial].
*   **Memory Complexity:** Requires storing 6 slopes and 6 constants per ray, increasing the ray structure size compared to the standard slab method which only needs origin, direction, and inverse direction [S1, unofficial].
*   **Performance:** The source reports the method is up to 18% faster and 14% faster on average compared to standard slab methods [KK86], improved versions [Smi98], robust versions [WBMS05], and the Plücker method [MW04] across various scenes and architectures [S1, unofficial].
*   **Strengths:** Division-free overlap test; independent 2D tests allow for potential parallelization; fast rejection [S1, unofficial].
*   **Limitations:** More complex to implement for all 26 ray classes; prone to IEEE floating-point issues with $-0.0$; does not compute distance natively (requires extra steps); memory overhead for precomputed values [S1, unofficial].

## Background
The Ray Slope AABB Test was proposed in a 2008 preprint by the Computer Graphics Lab at TU Braunschweig [S1, unofficial]. It was developed as an alternative to the standard slab method [KK86] and other variants like the improved version [Smi98] and the Plücker method [MW04] [S1, unofficial]. The method leverages the geometric property that a ray intersects an AABB if and only if its projections onto the three coordinate planes intersect the corresponding 2D bounding boxes [S1, unofficial]. The source code is noted to be available online [S1, unofficial].

## Sources
[S1] Fast Ray/Axis-Aligned Bounding Overlap Tests using Ray Slopes, https://www.cg.cs.tu-bs.de/upload/publications/fast-rayaxis-aligned-bounding-box-overlap-tests-using-ray-slopes.pdf, fetched 2026-11-16 (unofficial)
