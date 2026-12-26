# Wind-driven Particle Advection

Also called: BlowVoxel, BlowVoxelWithTrail

## Overview
Wind-driven Particle Advection displaces volumetric particles (voxels) through a static 3D wind vector field to simulate local cloud movement by sampling the wind based on the particle's normalized position within the volume bounds [S1, unofficial]. It builds on [Local Cloud Flow with FlowMap](2258-local-cloud-flow-with-flowmap.md) [S1, unofficial]. It differs from [Global Cloud Flow](2270-global-cloud-flow.md) and [Noise Texture Advection](10551-noise-texture-advection.md) by using a localized, discrete grid-based wind field and explicitly tracking particle positions against a vector field rather than advecting noise coordinates [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A particle position $\mathbf{p} = (x, y, z)$, typically in the range $[-0.5, 0.5]$ for $x, y$ and $[0, 1]$ for $z$; a wind data structure containing dimensions $W \times H \times D$ (where $W=H=m\_Wind.xy$) and a 1D array of 3D vectors `m_renderdata` [S1, unofficial].
*   **Output:** Updated particle position $\mathbf{p}'$; a boolean flag indicating if the particle has left the valid wind field or hit a zero-wind cell, requiring a reset [S1, unofficial].

**Data Structures:**
*   `m_Wind`: A structure holding integer dimensions, where `m_Wind.xy` represents the width and height of the wind grid (assumed square) and `m_Wind.z` represents the depth [S1, unofficial].
*   `m_renderdata`: A 1D array of 3D vectors stored in row-major order. The index for grid coordinates $(x_w, y_w, z_w)$ is calculated as:
    $$ \text{idx} = (z_w \cdot W + y_w) \cdot W + x_w $$
    where $W = H = m\_Wind.xy$ and $D = m\_Wind.z$ [S1, unofficial].

**Steps:**
1.  **Normalize Position:** Convert the particle's current position $\mathbf{p}$ to the normalized range $[0.0, 1.0]$ by adding $0.5$ to $x$ and $y$, and using $z$ directly, assuming input $x, y \in [-0.5, 0.5]$ and $z \in [0, 1]$ [S1, unofficial].
2.  **Boundary Check:** If any component of the normalized position is $< 0.0$ or $\ge 1.0$, the particle has left the valid wind field volume [S1, unofficial]. Return `true` to signal a reset is needed [S1, unofficial].
3.  **Calculate Grid Coordinates:** Compute the integer wind grid coordinates $(x_w, y_w, z_w)$ by multiplying the normalized position by the wind data dimensions: $x_w = \lfloor p_{norm,x} \cdot W \rfloor$, $y_w = \lfloor p_{norm,y} \cdot H \rfloor$, $z_w = \lfloor p_{norm,z} \cdot D \rfloor$, where $W = H = m\_Wind.xy$ and $D = m\_Wind.z$ [S1, unofficial].
4.  **Calculate Linear Index:** Compute the linear index in the 1D wind data array using row-major ordering: $\text{idx} = (z_w \cdot W + y_w) \cdot W + x_w$ [S1, unofficial].
5.  **Zero-Wind Check:** Retrieve the wind vector $\mathbf{v} = \text{m\_renderdata}[\text{idx}]$ [S1, unofficial]. If $\mathbf{v}$ is zero, return `true` to signal a reset [S1, unofficial].
6.  **Update Position:** Update the particle's position by adding the wind vector to the current position: $\mathbf{p}' = \mathbf{p} + \mathbf{v}$ [S1, unofficial]. Return `false` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def blow_voxel(pos: list[float], m_wind: dict, m_renderdata: list) -> bool:
    """
    Advection step for wind-driven particle.
    pos: Current particle position [x, y, z]
    m_wind: Dict with 'xy' (width/height) and 'z' (depth)
    m_renderdata: 1D list of [x, y, z] wind vectors
    Returns: True if particle needs reset, False otherwise
    """
    # Step 1: Normalize to [0.0, 1.0]
    norm_x = pos[0] + 0.5
    norm_y = pos[1] + 0.5
    norm_z = pos[2]
    
    # Step 2: Boundary Check
    if norm_x < 0.0 or norm_x >= 1.0 or norm_y < 0.0 or norm_y >= 1.0 or norm_z < 0.0 or norm_z >= 1.0:
        return True
        
    # Step 3: Calculate integer grid coordinates
    w = m_wind['xy']
    d = m_wind['z']
    wind_x = int(norm_x * w)
    wind_y = int(norm_y * w)
    wind_z = int(norm_z * d)
    
    # Step 4: Calculate linear index (row-major)
    # Matches source: ((z * W + y) * W) + x
    wind_index = (wind_z * w + wind_y) * w + wind_x
    
    # Step 5: Zero-wind check
    wind_vec = m_renderdata[wind_index]
    if wind_vec[0] == 0.0 and wind_vec[1] == 0.0 and wind_vec[2] == 0.0:
        return True
        
    # Step 6: Update position
    pos[0] += wind_vec[0]
    pos[1] += wind_vec[1]
    pos[2] += wind_vec[2]
    
    return False
```

**Parameters:**
*   `m_Wind.xy`: Wind grid width and height. Example resolutions from source data files include $128 \times 128$ [S1, unofficial].
*   `m_Wind.z`: Wind grid depth. Example resolutions from source data files include $74$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Handling:** Particles leaving the $[0,1]$ normalized volume or hitting zero-wind cells trigger a reset [S1, unofficial]. The implementation assumes the wind data volume is aligned such that edge cases are handled by this reset mechanism [S1, unofficial].
*   **Precision:** Integer casting for grid coordinates truncates towards zero, which matches the source implementation [S1, unofficial].

## Subtopics

### Particle Trail Advection
A variant that maintains a history of positions (a trail) for visualization [S1, unofficial]. It shifts the history list and adds the new position [S1, unofficial]. The algorithm stores the current front position as `previous_pos`, performs the standard normalization, boundary check, wind index calculation, and zero-wind check as `BlowVoxel`, calculates the new position by adding the wind vector, and then pushes the new position to the front of the list while popping the back element to maintain a fixed-length trail [S1, unofficial]. A pitfall is that updating the trail every frame might be too fast for visual clarity; the source code contains commented-out logic for throttling updates (e.g., `count % 5 == 0`), suggesting that updating every frame is the active but potentially suboptimal choice [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per particle per frame, as the method performs a constant number of arithmetic operations, array lookups, and comparisons [G].
*   **Memory Complexity:** $O(1)$ per particle for position storage, plus $O(W \cdot H \cdot D)$ for the wind field grid [G].
*   **Measured Performance and Scaling:** Not given in the sources.
*   **Strengths:** Simple to implement and efficient for local, discrete wind effects without requiring complex interpolation [G].
*   **Limitations:** Discrete grid sampling can lead to aliasing or blocky movement if the wind grid resolution is low; particles may disappear if they hit zero-wind cells or boundaries without robust reset logic [S1, unofficial].
*   **When to use:** Suitable for stylized or low-resolution cloud effects where local wind patterns are defined by a discrete grid [G].

## Background
The method originates from the `CloudRender-PointSplatting` repository by qqdiguo, an unofficial implementation of cloud rendering using point splatting [S1, unofficial]. The implementation is written in C++ and integrates with a larger rendering system that manages Gaussian texture parameters and voxel size structures [S1, unofficial]. The `BlowVoxel` function animates voxels based on a pre-computed wind data file, with grid dimensions parsed from filenames following the format `cloud-er_<W>_z<D>_<bytes>.raw` [S1, unofficial].

## Sources
[S1] qqdiguo/CloudRender-PointSplatting, https://github.com/qqdiguo/CloudRender-PointSplatting, fetched 2026-10-28 (unofficial)
