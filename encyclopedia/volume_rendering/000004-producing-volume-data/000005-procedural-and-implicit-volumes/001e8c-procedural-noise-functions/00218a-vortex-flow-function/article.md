# Vortex Flow Function

Also called: Helical Path Animation, Spiral Vortex Function, helical turbulence, swirling gas animation, vortex function

## Overview
The Vortex Flow Function is a procedural technique for generating gas animation by moving a sample point through a solid noise space along a helical path, optionally modified by noise for randomness [S1, unofficial]. It simulates swirling gas motion by rotating points around a cylinder axis based on distance from the center and frame number [S1, unofficial].

## How it works
The method calculates a displacement vector for a query point $\mathbf{P}$ based on its position relative to a vortex center and axis, then samples a noise function at a transformed location [S1, unofficial]. Two primary variants are described: a **Helical Path** variant for rising or rolling gas, and a **Rotational Vortex** variant for angular momentum-based flow [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   Query point $\mathbf{P}$ (or `pnt`/`pt`) [S1, unofficial].
    *   Vortex center $\mathbf{C}$ (or `ff->center`) [S1, unofficial].
    *   Vortex axis $\mathbf{A}$ (e.g., `ff->axis`) [S1, unofficial].
    *   Frame number `frame_num` [S1, unofficial].
    *   Parameters:
        *   `parms[0]`: Base rotation speed coefficient [S1, unofficial].
        *   `parms[1]`: Exponent for distance-based rotation falloff (Helical) or power for density mapping (Rotational) [S1, unofficial].
        *   `parms[2]`: Maximum vortex strength [S1, unofficial].
        *   `parms[3]`: Multiplier for the `offset` array in the radial falloff calculation [S1, unofficial].
        *   `parms[4]`: Frame number where vortex strength begins to increase [S1, unofficial].
        *   `parms[5]`: Frame number where vortex strength reaches maximum [S1, unofficial].
        *   `distance`: Maximum radius of vortex influence [S1, unofficial].
        *   `falloff_start`: Distance inside which vortex has full strength [S1, unofficial].
        *   `SWIRL_FRAMES`: Frames for one full 360-degree swirl cycle (Helical) [S1, unofficial].
        *   `RAD1`, `RAD2`: Constants for elliptical path shape (Helical) [S1, unofficial].
        *   `DOWN`: Vertical offset constant (Helical) [S1, unofficial].
        *   `vol.shape.center`, `vol.shape.inv_rad_sq.y`, `vol.shape.inv_rad.y`: Volume bounding box properties (Helical) [S1, unofficial].
*   **Outputs**:
    *   Density value (Helical variant) [S1, unofficial].
    *   Direction/Velocity vector $\mathbf{V}$, `percent_to_use`, and `velocity` (Rotational variant) [S1, unofficial].

### Data Structures
*   **Precomputed Tables**:
    *   `pow_table[POW_TABLE_SIZE]`: Maps turbulence values to density [S1, unofficial].
    *   `ramp[RAMP_SIZE]`: Maps radial distance to falloff factor [S1, unofficial].
    *   `offset[OFFSET_SIZE]`: External array of precomputed values used to modulate vertical falloff [S1, unofficial].
*   **State**:
    *   `calcd`: Boolean flag to ensure static initialization occurs once [S1, unofficial].
    *   `theta`, `down`, `cos_theta2`, `sin_theta2`: Precomputed helical path constants [S1, unofficial].

### Steps

#### Variant 1: Helical Path Animation
This variant moves the sample point along a helix to simulate rising or rolling gas [S1, unofficial].

1.  **Initialization** (Execute once):
    *   Compute `theta = (frame_num % SWIRL_FRAMES) * SWIRL` [S1, unofficial].
    *   Compute `down = frame_num * DOWN * 3.0 + 4.0` [S1, unofficial].
    *   Compute `cos_theta2 = RAD1 * cos(theta) + 2.0` [S1, unofficial].
    *   Compute `sin_theta2 = RAD2 * sin(theta) - 2.0` [S1, unofficial].
    *   Populate `pow_table`: For $i$ from `POW_TABLE_SIZE-1` down to 0:
        $$ \text{pow\_table}[i] = \left( \frac{i}{\text{POW\_TABLE\_SIZE}-1} \cdot \text{parms}[1] \cdot 2.0 \right)^{\text{parms}[2]} $$ [S1, unofficial].
    *   Populate `ramp` table using `make_ramp_table` [S1, unofficial].

2.  **Calculate Direction Vector**:
    *   Compute noise offset: `tmp = fast_noise(P)` [S1, unofficial].
    *   `direction.x = P.x + cos_theta2 + tmp` [S1, unofficial].
    *   `direction.y = P.y - down + tmp` [S1, unofficial].
    *   `direction.z = P.z + sin_theta2 + tmp` [S1, unofficial].

3.  **Evaluate Turbulence**:
    *   `turb = fast_turbulence(direction)` [S1, unofficial].

4.  **Map to Density**:
    *   `density = pow_table[(int)(turb * 0.5 * (POW_TABLE_SIZE - 1))]` [S1, unofficial].

5.  **Apply Radial Falloff**:
    *   Calculate distance squared from volume center $\mathbf{C}_{vol}$: `diff = vol.shape.center - P`; `dist_sq = diff.dot(diff)` [S1, unofficial].
    *   `density_max = dist_sq * vol.shape.inv_rad_sq.y` [S1, unofficial].
    *   Add auxiliary noise: `density_max += parms[3] * offset[(int)((P.x+P.y+P.z)*100) & (OFFSET_SIZE-1)]` [S1, unofficial].
    *   If `density_max >= 0.25`:
        *   `i = (density_max - 0.25) * 4/3 * RAMP_SIZE` [S1, unofficial].
        *   `i = min(i, RAMP_SIZE - 1)` [S1, unofficial].
        *   `density *= ramp[i]`.

6.  **Apply Vertical Falloff**:
    *   `dist = P.y - C_{vol}.y` [S1, unofficial].
    *   If `dist > 0.0`:
        *   `dist = (dist + offset[(int)((P.x+P.y+P.z)*100) & (OFFSET_SIZE-1)] * 0.1) * vol.shape.inv_rad.y` [S1, unofficial].
        *   If `dist > 0.05`:
            *   `offset2 = (dist - 0.05) * 1.111111` [S1, unofficial].
            *   `offset2 = 1 - (e^{\text{offset2}} - 1.0) / 1.718282` [S1, unofficial].
            *   `offset2 *= parms[1]` [S1, unofficial].
            *   `density *= offset2`.

#### Variant 2: Rotational Vortex Function
This variant calculates a velocity/direction vector by rotating the point around the vortex axis [S1, unofficial].

1.  **Calculate Distance**:
    *   `diff = P - C` [S1, unofficial].
    *   `dist = sqrt(diff.dot(diff))` [S1, unofficial].
    *   `dist2 = dist / distance` [S1, unofficial].

2.  **Calculate Rotation Angle**:
    *   $$ \theta = \frac{\text{parms}[0] \cdot (1 + 0.001 \cdot \text{frame\_num})}{(0.1 + \text{dist2} \cdot 0.9)^{\text{parms}[1]}} $$ [S1, unofficial].
    *   *Note*: A physically more realistic variant uses conservation of angular momentum: $\theta = C / r$ [S1, unofficial].

3.  **Transform Point**:
    *   Generate rotation matrix $\mathbf{M}$ for rotation by $\theta$ about axis $\mathbf{A}$ [S1, unofficial].
    *   $\mathbf{P}_{rot} = \mathbf{M} \mathbf{P}$ [S1, unofficial].

4.  **Calculate Direction**:
    *   $\mathbf{V} = \mathbf{P}_{rot} - \mathbf{P}$ [S1, unofficial].

5.  **Calculate Strength (`percent_to_use`)**:
    *   Calculate `ratio_mult`:
        *   If `frame_num < parms[4]`: `ratio_mult = 0` [S1, unofficial].
        *   If `parms[4] <= frame_num <= parms[5]`:
            $$ \text{ratio\_mult} = \frac{\text{frame\_num} - \text{parms}[4]}{\text{parms}[5] - \text{parms}[4]} \cdot \text{parms}[2] $$ [S1, unofficial].
        *   Else: `ratio_mult = parms[2]` [S1, unofficial].
    *   Calculate `percent_to_use`:
        *   If `dist > distance`: `percent_to_use = 0` [S1, unofficial].
        *   If `dist < falloff_start`: `percent_to_use = 1.0 * ratio_mult` [S1, unofficial].
        *   Else:
            $$ d2 = \frac{\text{dist} - \text{falloff\_start}}{\text{distance} - \text{falloff\_start}} $$ [S1, unofficial].
            $$ \text{percent\_use} = \frac{\cos(d2 \cdot \pi) + 1.0}{2} \cdot \text{ratio\_mult} $$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vector3(self.x * s, self.y * s, self.z * s)
    def dot(self, other): return self.x*other.x + self.y*other.y + self.z*other.z
    def length(self): return math.sqrt(self.dot(self))

def fast_noise(p):
    # Source does not define fast_noise; standard noise evaluation [G]
    return math.sin(p.x * 1.7 + p.y * 2.3) * math.cos(p.z * 3.1)

def fast_turbulence(p):
    # Source does not define fast_turbulence; standard turbulence evaluation [G]
    return fast_noise(p) + 0.5 * fast_noise(p * 2.0) + 0.25 * fast_noise(p * 4.0)

def make_ramp_table(size):
    # Generates a linear falloff ramp [G]
    return [1.0 - i / (size - 1) for i in range(size)]

def generate_offset_table(size):
    # Generates auxiliary noise offsets [G]
    return [math.sin(i * 0.1) for i in range(size)]

def rotation_matrix(axis, angle):
    # Standard 3D rotation matrix about axis [G]
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1 - c
    return [
        [t*x*x + c, t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z, t*y*y + c, t*y*z - s*x],
        [t*x*z - s*y, t*y*z + s*x, t*z*z + c]
    ]

def transform_xyz(mat, p):
    # Standard 3D vector transformation [G]
    return Vector3(
        mat[0][0]*p.x + mat[0][1]*p.y + mat[0][2]*p.z,
        mat[1][0]*p.x + mat[1][1]*p.y + mat[1][2]*p.z,
        mat[2][0]*p.x + mat[2][1]*p.y + mat[2][2]*p.z
    )

def vortex_flow_helical(P, frame_num, params, vol_shape):
    """
    Variant 1: Helical Path Animation.
    Returns density value.
    """
    SWIRL_FRAMES = params.get('SWIRL_FRAMES', 60)
    SWIRL = 2 * math.pi / SWIRL_FRAMES
    RAD1 = params.get('RAD1', 1.0)
    RAD2 = params.get('RAD2', 1.0)
    DOWN = params.get('DOWN', 1.0)
    POW_TABLE_SIZE = params.get('POW_TABLE_SIZE', 256)
    RAMP_SIZE = params.get('RAMP_SIZE', 64)
    OFFSET_SIZE = params.get('OFFSET_SIZE', 256)
    
    if not hasattr(vortex_flow_helical, 'initialized'):
        vortex_flow_helical.pow_table = [0.0] * POW_TABLE_SIZE
        vortex_flow_helical.ramp = make_ramp_table(RAMP_SIZE)
        vortex_flow_helical.offset = generate_offset_table(OFFSET_SIZE)
        vortex_flow_helical.initialized = True

    theta = (frame_num % SWIRL_FRAMES) * SWIRL
    down = frame_num * DOWN * 3.0 + 4.0
    cos_theta2 = RAD1 * math.cos(theta) + 2.0
    sin_theta2 = RAD2 * math.sin(theta) - 2.0
    
    p1 = params.get('parms1', 1.0)
    p2 = params.get('parms2', 2.0)
    for i in range(POW_TABLE_SIZE - 1, -1, -1):
        val = (i / (POW_TABLE_SIZE - 1)) * p1 * 2.0
        vortex_flow_helical.pow_table[i] = val ** p2

    tmp = fast_noise(P)
    direction = Vector3(
        P.x + cos_theta2 + tmp,
        P.y - down + tmp,
        P.z + sin_theta2 + tmp
    )
    
    turb = fast_turbulence(direction)
    
    idx = int(turb * 0.5 * (POW_TABLE_SIZE - 1))
    density = vortex_flow_helical.pow_table[idx]
    
    diff = vol_shape.center - P
    dist_sq = diff.dot(diff)
    density_max = dist_sq * vol_shape.inv_rad_sq.y
    
    offset_idx = int((P.x + P.y + P.z) * 100) & (OFFSET_SIZE - 1)
    density_max += params.get('parms3', 0.0) * vortex_flow_helical.offset[offset_idx]
    
    if density_max >= 0.25:
        i = int((density_max - 0.25) * 4 / 3 * RAMP_SIZE)
        i = min(i, RAMP_SIZE - 1)
        density *= vortex_flow_helical.ramp[i]
        
    dist_y = P.y - vol_shape.center.y
    if dist_y > 0.0:
        dist_y_norm = (dist_y + vortex_flow_helical.offset[offset_idx] * 0.1) * vol_shape.inv_rad.y
        if dist_y_norm > 0.05:
            offset2 = (dist_y_norm - 0.05) * 1.111111
            offset2 = 1 - (math.exp(offset2) - 1.0) / 1.718282
            offset2 *= params.get('parms1', 1.0)
            density *= offset2
            
    return density

def vortex_flow_rotational(P, center, axis, frame_num, params):
    """
    Variant 2: Rotational Vortex Function.
    Returns (direction_vector, percent_to_use, velocity).
    """
    distance = params.get('distance', 10.0)
    falloff_start = params.get('falloff_start', 2.0)
    p0 = params.get('parms0', 1.0)
    p1 = params.get('parms1', 2.0)
    p2 = params.get('parms2', 1.0)
    start_frame = params.get('parms4', 0)
    end_frame = params.get('parms5', 60)
    
    diff = P - center
    dist = diff.length()
    dist2 = dist / distance
    
    theta = (p0 * (1 + 0.001 * frame_num)) / ((0.1 + dist2 * 0.9) ** p1)
    
    mat = rotation_matrix(axis, theta)
    P_rot = transform_xyz(mat, P)
    
    dir_vec = P_rot - P
    
    if frame_num < start_frame:
        ratio_mult = 0.0
    elif frame_num <= end_frame:
        ratio_mult = ((frame_num - start_frame) / (end_frame - start_frame)) * p2
    else:
        ratio_mult = p2
        
    if dist > distance:
        percent_to_use = 0.0
        velocity = 1.0
    elif dist < falloff_start:
        percent_to_use = 1.0 * ratio_mult
        velocity = 1.0 + (1.0 - (dist / falloff_start))
    else:
        d2 = (dist - falloff_start) / (distance - falloff_start)
        percent_to_use = ((math.cos(d2 * math.pi) + 1.0) * 0.5) * ratio_mult
        velocity = 1.0 + (1.0 - (dist / falloff_start))
        
    return dir_vec, percent_to_use, velocity
```

### Edge Cases and Pitfalls
*   **Division by Zero**: In the rotational variant, `dist` can be zero if the query point is exactly at the vortex center. The formula for `theta` divides by a term involving `dist2`, but `dist2` is scaled. However, `velocity` calculation involves `dist / falloff_start`. If `falloff_start` is 0, this fails. Ensure `falloff_start > 0` [G].
*   **Precision**: The `pow_table` indexing relies on `turb` being in a specific range (typically [-1, 1] or [0, 1] depending on `fast_turbulence`) [S1, unofficial]. If `turb` exceeds these bounds, the index may go out of range. Clamp `turb` or ensure the noise function output is normalized [G].
*   **Boundary Conditions**: The radial falloff uses a ramp table. If `density_max` is very large, the index calculation `i = (density_max - 0.25) * 4/3 * RAMP_SIZE` must be clamped to `RAMP_SIZE - 1` [S1, unofficial].
*   **Helical Path Drift**: The `down` variable increases linearly with `frame_num`. Over long animations, this can cause the sampling point to drift far from the volume of interest. Periodic resetting or wrapping of `frame_num` or `down` may be necessary [G].

## Subtopics

### [Smoke Column with Helical Displacement](2743-smoke-column-with-helical-displacement.md)
Creates a single column of rising smoke by deforming a vertical cylinder, simulating natural dispersion, turbulence, and swirling motion. It differs from its parent [Vortex Flow Function](2538-vortex-flow-function.md) by explicitly combining a height-dependent density falloff and turbulence increase with a vertical helical displacement field to bend and swirl the column, rather than relying solely on rotational flow around a static axis.

### [Analytical Vector Fields](3124-analytical-vector-fields.md)
Analytical vector fields generate flow data by evaluating explicit mathematical functions of position and time, rather than interpolating from simulation grids or particle systems. This approach allows for arbitrary resolution and seamless infinite domains, making it suitable for procedural volume rendering where memory constraints prohibit storing large velocity fields. The strategy produces visually appealing results but is not applicable to actual simulation data.

## Operating characteristics
*   **Time Complexity**: $O(1)$ per sample point, assuming constant-time noise evaluation and table lookups. The rotational variant requires a matrix-vector multiplication (9 multiplications, 6 additions) per sample [G].
*   **Memory Complexity**: $O(N)$ for precomputed tables (`pow_table`, `ramp`, `offset`), where $N$ is the table size (typically 64-256). Static state is minimal [G].
*   **Performance**: Very fast, suitable for real-time rendering or high-resolution volume rendering where simulation data is unavailable. The helical variant is slightly faster as it avoids matrix operations, relying on precomputed sine/cosine values [G].
*   **Strengths**:
    *   Produces visually convincing swirling gas effects (steam, fog, smoke) without simulation [S1, unofficial].
    *   Infinite domain (procedural) [G].
    *   Easy to animate via frame number [S1, unofficial].
    *   Low memory footprint [G].
*   **Limitations**:
    *   Not a physically accurate simulation of turbulence (e.g., does not conserve mass or momentum strictly, though angular momentum variant improves this) [S1, unofficial].
    *   Helical path can exhibit visible repetition if `SWIRL_FRAMES` is small or noise is not sufficiently random [G].
    *   Requires tuning of multiple parameters (`RAD1`, `RAD2`, `DOWN`, etc.) to achieve desired look [G].
*   **When to Use**: Procedural gas effects, steam, smoke columns, fog rolls, where simulation is too expensive or unnecessary [G].
*   **When Not to Use**: When physically accurate fluid dynamics are required, or when the flow field must interact with complex, changing geometry in a way that simple helical paths cannot capture [G].

## Background
The Vortex Flow Function originates from procedural modeling techniques for gases and fluids, specifically described in David Ebert's work on procedural modeling, animation, and rendering of gases, fluids, and textures [S1, unofficial]. The techniques are inspired by earlier work on helical paths for gas animation, such as the moving marble function, and incorporate ideas from Karl Sims [S1, unofficial]. The method extends 2D polar coordinate functions to 3D to simulate vortices, using the frame number to drive rotation [S1, unofficial]. Variants based on conservation of angular momentum ($\theta = C/r$) are noted as providing more realistic motion than linear/frame-dependent calculations [S1, unofficial].

## Sources
[S1] Procedural Modeling, Animation, and Rendering of Gases, Fluids, and Textures, https://www.researchgate.net/profile/David-Ebert-4/publication/2786953_Procedural_Modeling_Animation_and_Rendering_of_Gases_Fluids_and_Textures/links/00b7d51a73e42a3c4e000000/Procedural-Modeling-Animation-and-Rendering-of-Gases-Fluids-and-Textures.pdf, fetched 2026-10-31 (unofficial)
