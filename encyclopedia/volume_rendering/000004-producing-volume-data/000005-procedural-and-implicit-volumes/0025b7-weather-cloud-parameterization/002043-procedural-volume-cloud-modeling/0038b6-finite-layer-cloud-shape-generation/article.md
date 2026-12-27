# Finite Layer Cloud Shape Generation

Also called: Layer Cloud Side Profile, Natural XY Edge Envelope

## Overview
Finite Layer Cloud Shape Generation is a procedural method for constructing the 3D volume shapes of layer cloud types (Cirrus, Altostratus, Nimbostratus, Stratocumulus, Stratus) by assembling a chain of connected 3D ellipsoidal lobes [S1, unofficial]. It solves the geometric artifact where extruding a 2D cloud contour into a column creates a degenerate cylinder along the Z-axis, instead producing a natural side edge with vertical presence variation [S1, unofficial]. It differs from its siblings [Cumulonimbus and Cumulus Shape Generation](8296-cumulonimbus-and-cumulus-shape-generation.md) and [IsimCloudTexture density evaluation](3530-isimcloudtexture-density-evaluation.md) by specifically targeting the flat, stratified structure of layer clouds rather than convective or generic volumetric structures [S1, unofficial].

## How it works
The method generates a signed distance field or density contour in the XY plane, modulated by a vertical Gaussian presence function, to define the cloud's lateral boundary [S1, unofficial].

### Inputs and Outputs
- **Inputs**:
  - `x, y, z`: Coordinate arrays (typically normalized -1 to 1) [S1, unofficial].
  - `type_id`: Integer identifier for the cloud type [S1, unofficial].
  - `rng`: Random number generator instance for procedural variation [S1, unofficial].
  - `edge_noise`: Noise array for organic edge variation [S1, unofficial].
  - `variation`: Rotation angle for the cloud profile [S1, unofficial].
- **Outputs**:
  - `final_contour`: A scalar field representing the organic cloud edge, where values > 0 indicate cloud volume [S1, unofficial].

### Data Structures
- **Lobe Specification Tuple**: `(center_x, center_y, radius_x, radius_y, weight, lobe_z, lobe_z_radius)` [S1, unofficial].
- **Shape Profile Parameters**: Retrieved via `_layer_shape_profile(type_id)`, returning `(center_z, half_height, top_wobble, bottom_wobble, thickness_variance, cap_taper, side_edge_variation)` [S1, unofficial].

### Parameters and Constants
- `LAYER_CLOUD_TYPE_IDS`: `frozenset((3, 5, 6, 7, 8))` [S1, unofficial].
- **Persistent Support Values** (vertical base density):
  - Type 3: 0.36
  - Type 5: 0.40
  - Type 6: 0.50
  - Type 7: 0.24
  - Type 8: 0.44 [S1, unofficial].
- **Typical Dimensions** (for generation):
  - `major_length`: Uniform(0.45, 0.72) [S1, unofficial].
  - `cross_width`: Uniform(0.22, 0.46) [S1, unofficial].
  - `radius_x`: Uniform(0.14, 0.30) [S1, unofficial].
  - `radius_y`: Uniform(0.12, 0.28) [S1, unofficial].

### Steps

1. **Generate Lobe Specifications**:
   - Determine `major_angle = rng.uniform(-π, π)` [S1, unofficial].
   - Calculate direction vectors: `direction = (cos(major_angle), sin(major_angle))`, `perpendicular = (-direction[1], direction[0])` [S1, unofficial].
   - Get shape profile for `type_id` to obtain `center_z` and `half_height` [S1, unofficial].
   - Generate `count` (7–13) positions along the major axis: `positions_along = linspace(-0.88, 0.88, count) + rng.normal(0.0, 0.09, count)` [S1, unofficial].
   - For each position:
     - `along = position_along * major_length` [S1, unofficial].
     - `cross = rng.normal(0.0, cross_width * 0.62)` [S1, unofficial].
     - `position = (center_x, center_y) + direction * along + perpendicular * cross` [S1, unofficial].
     - `radius_x = rng.uniform(0.14, 0.30)`, `radius_y = rng.uniform(0.12, 0.28)` [S1, unofficial].
     - `lobe_z = center_z + rng.uniform(-0.48, 0.48) * half_height` [S1, unofficial].
     - `lobe_z_radius = rng.uniform(0.58, 1.04) * half_height` [S1, unofficial].
     - `weight = rng.uniform(0.54, 0.98)` [S1, unofficial].
     - Append `(position[0], position[1], radius_x, radius_y, weight, lobe_z, lobe_z_radius)` to `edge_lobe_specs` [S1, unofficial].
   - Add 1–3 side lobes to prevent degeneracy:
     - `along = rng.uniform(-0.58, 0.58) * major_length` [S1, unofficial].
     - `cross = choice([-1, 1]) * uniform(0.60, 1.18) * cross_width` [S1, unofficial].
     - Generate similar radius/weight parameters and append to `edge_lobe_specs` [S1, unofficial].

2. **Evaluate Density Field**:
   - Rotate coordinates: `local_x, local_y = rotated_xy(x, y, variation)` [S1, unofficial].
   - Initialize `lobe_field = zeros_like(x, dtype=float32)` [S1, unofficial].
   - For each lobe in `edge_lobe_specs` (`cx, cy, rx, ry, w, lz, lZR`):
     - Rotate lobe center: `lcx = cos(variation)*cx + sin(variation)*cy`, `lcy = -sin(variation)*cx + cos(variation)*cy` [S1, unofficial].
     - Calculate 2D lobe contribution:
       $$ lobe = \exp\left( -\left( \frac{local_x - lcx}{rx \cdot 1.15} \right)^2 - \left( \frac{local_y - lcy}{ry \cdot 1.15} \right)^2 \right) $$
     - Calculate vertical presence:
       $$ persistent\_support = \text{lookup}(type\_id) $$
       $$ vertical\_presence = persistent\_support + (1.0 - persistent\_support) \cdot \exp\left( -\left( \frac{z - lz}{\max(lZR, 0.001)} \right)^2 \right) $$
     - Add to field: `lobe_field += float32(w * vertical_presence) * lobe` [S1, unofficial].

3. **Apply Horizontal Taper**:
   - Get `horizontal_taper` from shape profile [S1, unofficial].
   - Calculate `normalized_height = abs(z - center_z) / max(half_height, 0.001)` [S1, unofficial].
   - Calculate taper mask: `cap_taper_mask = smoothstep((normalized_height - 0.12) / 0.88)` [S1, unofficial].
   - Calculate taper field: `cap_taper = horizontal_taper * cap_taper_mask` [S1, unofficial].

4. **Final Contour Calculation**:
   - Calculate contour:
     $$ contour = lobe\_field + (edge\_noise - 0.5) \cdot (0.62 + 0.30 \cdot side\_variation) - cap\_taper $$
   - Apply organic smoothing:
     $$ organic = smoothstep\left( \frac{contour - 0.30}{0.48} \right) $$
   - Apply final edge guard (clears only outermost voxels):
     $$ screen\_distance = \min(x+1, 1-x, y+1, 1-y) $$
     $$ final\_guard = safe\_edge\_fade(screen\_distance, 0.0, 0.045) $$
   - Return `organic * final_guard` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def finite_layer_cloud_shape_generation(x, y, z, type_id, rng, edge_noise, variation):
    """
    Generates the 3D shape contour for layer clouds.
    x, y, z: numpy arrays of coordinates.
    type_id: int, cloud type ID (3, 5, 6, 7, 8).
    rng: numpy.random.Generator.
    edge_noise: numpy array of noise values.
    variation: float, rotation angle.
    """
    # Fallback for type_id if not in layer set
    if type_id not in {3, 5, 6, 7, 8}:
        type_id = 5

    # Step 1: Generate Lobe Specifications
    major_angle = rng.uniform(-np.pi, np.pi)
    direction = np.array([np.cos(major_angle), np.sin(major_angle)])
    perpendicular = np.array([-direction[1], direction[0]])
    
    major_length = rng.uniform(0.45, 0.72)
    cross_width = rng.uniform(0.22, 0.46)
    
    # Get shape profile parameters
    center_z, half_height, _, _, _, horizontal_taper, side_edge_variation = _layer_shape_profile(type_id)
    
    count = rng.integers(7, 14)
    positions_along = np.linspace(-0.88, 0.88, count) + rng.normal(0.0, 0.09, size=count)
    
    edge_lobe_specs = []
    center_x, center_y = 0.0, 0.0
    
    # Main chain lobes
    for pos_along in positions_along:
        along = pos_along * major_length
        cross = rng.normal(0.0, cross_width * 0.62)
        position = np.array([center_x, center_y]) + direction * along + perpendicular * cross
        
        radius_x = rng.uniform(0.14, 0.30)
        radius_y = rng.uniform(0.12, 0.28)
        lobe_z = center_z + rng.uniform(-0.48, 0.48) * half_height
        lobe_z_radius = rng.uniform(0.58, 1.04) * half_height
        weight = rng.uniform(0.54, 0.98)
        
        edge_lobe_specs.append((position[0], position[1], radius_x, radius_y, weight, lobe_z, lobe_z_radius))
        
    # Side lobes
    num_side_lobes = rng.integers(1, 4)
    for _ in range(num_side_lobes):
        along = rng.uniform(-0.58, 0.58) * major_length
        cross_sign = rng.choice([-1, 1])
        cross = cross_sign * rng.uniform(0.60, 1.18) * cross_width
        position = np.array([center_x, center_y]) + direction * along + perpendicular * cross
        
        radius_x = rng.uniform(0.14, 0.30)
        radius_y = rng.uniform(0.12, 0.28)
        lobe_z = center_z + rng.uniform(-0.48, 0.48) * half_height
        lobe_z_radius = rng.uniform(0.58, 1.04) * half_height
        weight = rng.uniform(0.54, 0.98)
        
        edge_lobe_specs.append((position[0], position[1], radius_x, radius_y, weight, lobe_z, lobe_z_radius))

    # Step 2: Evaluate Density Field
    local_x, local_y = _rotated_xy(x, y, variation)
    lobe_field = np.zeros_like(x, dtype=np.float32)
    
    persistent_supports = {3: 0.36, 5: 0.40, 6: 0.50, 7: 0.24, 8: 0.44}
    persistent_support = persistent_supports[type_id]
    
    for cx, cy, rx, ry, w, lz, lZR in edge_lobe_specs:
        # Rotate lobe center
        cos_v = np.cos(variation)
        sin_v = np.sin(variation)
        lcx = cos_v * cx + sin_v * cy
        lcy = -sin_v * cx + cos_v * cy
        
        # 2D Lobe
        dx = (local_x - lcx) / (rx * 1.15)
        dy = (local_y - lcy) / (ry * 1.15)
        lobe = np.exp(-(dx**2 + dy**2))
        
        # Vertical Presence
        z_diff = z - lz
        lobe_z_radius_safe = max(lZR, 0.001)
        vertical_presence = persistent_support + (1.0 - persistent_support) * np.exp(-(z_diff / lobe_z_radius_safe)**2)
        
        lobe_field += np.float32(w * vertical_presence) * lobe

    # Step 3: Horizontal Taper
    normalized_height = np.abs(z - center_z) / max(half_height, 0.001)
    cap_taper_mask = _smoothstep((normalized_height - 0.12) / 0.88)
    cap_taper = horizontal_taper * cap_taper_mask

    # Step 4: Final Contour
    contour = lobe_field + (edge_noise - 0.5) * (0.62 + 0.30 * side_edge_variation) - cap_taper
    organic = _smoothstep((contour - 0.30) / 0.48)
    
    screen_distance = np.minimum.reduce([x + 1.0, 1.0 - x, y + 1.0, 1.0 - y])
    final_guard = _safe_edge_fade(screen_distance, 0.0, 0.045)
    
    return organic * final_guard

def _rotated_xy(x, y, angle):
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return x * cos_a - y * sin_a, x * sin_a + y * cos_a

def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

def _safe_edge_fade(distance, min_val, max_val):
    # Linear fade from 1.0 at max_val to 0.0 at min_val
    return np.clip((distance - min_val) / (max_val - min_val), 0.0, 1.0)

def _layer_shape_profile(type_id):
    # Returns (center_z, half_height, top_wobble, bottom_wobble, thickness_variance, cap_taper, side_edge_variation)
    # Only type 6 parameters are explicitly given in the sources; others use a standard default [G].
    profiles = {
        3: (0.0, 0.5, 0.1, 0.1, 0.3, 0.3, 1.0),
        5: (0.0, 0.5, 0.1, 0.1, 0.3, 0.3, 1.0),
        6: (-0.03, 0.58, 0.180, 0.285, 0.40, 0.39, 1.10),
        7: (0.0, 0.5, 0.1, 0.1, 0.3, 0.3, 1.0),
        8: (0.0, 0.5, 0.1, 0.1, 0.3, 0.3, 1.0),
    }
    return profiles.get(type_id, (0.0, 0.5, 0.1, 0.1, 0.3, 0.3, 1.0))
```

### Edge Cases and Pitfalls
- **Degeneracy**: Without side lobes, the cloud may degenerate into a simple cylinder along the Z-axis. The method explicitly adds 1–3 side lobes to prevent this [S1, unofficial].
- **Boundary Clearing**: The final guard clears only the outermost voxels; the main contour naturally goes to zero before reaching this boundary [S1, unofficial].
- **Division by Zero**: `lobe_z_radius` and `half_height` must be clamped to a minimum of 0.001 to avoid division by zero in vertical presence calculations [S1, unofficial].

## Subtopics

### [Cumulonimbus and Cumulus Shape Generation](8296-cumulonimbus-and-cumulus-shape-generation.md)
Generates non-spherical, multi-lobed shapes for convective clouds. Choose when modeling vertical development and irregular tops/bases.

### [Query Shape Generation from Vertical Sketch](13408-query-shape-generation-from-vertical-sketch.md)
Extrudes a 2D sketch into an ellipsoidal volume for database retrieval. Choose when converting artistic sketches to volumetric data for similarity matching.

## Operating characteristics
- **Time Complexity**: Linear with respect to the number of voxels and the number of lobes [S1, unofficial].
- **Evaluation Loop**: The evaluation involves a loop over `edge_lobe_specs` (typically 8–16 lobes) per voxel [S1, unofficial].
- **Memory Complexity**: Low. Requires storage for the coordinate arrays, noise, and the lobe specifications [S1, unofficial].
- **Texture Generation**: No large 3D textures are generated during the shape definition phase; it outputs a scalar field [S1, unofficial].
- **Performance**: Efficient for procedural generation. The use of Gaussian functions and smoothsteps allows for fast evaluation on GPU or CPU [S1, unofficial].
- **Strengths**: Produces natural, non-degenerate layer cloud shapes with organic edge variation. Avoids the "cylinder" artifact of simple extrusion [S1, unofficial].
- **Limitations**: Specific to layer cloud types. Not suitable for convective clouds (Cumulus/Cumulonimbus) without modification [S1, unofficial].
- **When to Use**: When generating volume data for Cirrus, Altostratus, Nimbostratus, Stratocumulus, or Stratus clouds [S1, unofficial].
- **When Not to Use**: For convective clouds or when a simple cylindrical cloud shape is desired [S1, unofficial].

## Background
The method originates from the "Noise-Cloud" project, an unofficial implementation of procedural cloud generation techniques [S1, unofficial]. It is designed to integrate with volume rendering pipelines, specifically for Unreal Engine 5, as indicated by the volume encoding version "ue5-volume-rg-atlas-v7-undulating-finite-layer-clouds" [S1, unofficial]. The technique addresses the limitations of earlier procedural cloud methods that relied on simple extrusion, providing a more physically plausible shape for layer clouds [S1, unofficial].

## Sources
[S1] mingtu149411/Noise-Cloud, https://github.com/mingtu149411/Noise-Cloud, fetched 2026-10-27 (unofficial)
