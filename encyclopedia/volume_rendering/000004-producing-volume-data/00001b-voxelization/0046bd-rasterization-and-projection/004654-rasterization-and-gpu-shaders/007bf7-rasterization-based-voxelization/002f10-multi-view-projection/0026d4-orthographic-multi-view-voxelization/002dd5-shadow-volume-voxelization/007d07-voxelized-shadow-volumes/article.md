# Voxelized Shadow Volumes

Also called: Epipolar Space Voxelized Shadow Volumes

## Overview
Voxelized Shadow Volumes (VSV) is a visibility query technique for volumetric rendering that voxelizes shadow volumes into a 3D grid parameterized in epipolar space, allowing cache-coherent lookups of binary visibility samples along view rays [S1, unofficial]. Unlike traditional shadow volumes which require significant fill rate that increases with higher frequency shadows, or shadow maps which lead to incoherent and redundant memory access when sampling points in volume rather than on surfaces, VSV decouples shadow volume fill rate from geometric complexity and screen resolution [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scene geometry vertices, eye-space light position ($esLPos$), and eye-space vertex positions ($esVPos$) [S1, unofficial].
*   **Output:** A 2D GPU texture (the VSV) where each texel stores 128 binary visibility samples in a 32-bit uint RGBA texture, representing samples in the $\Phi$ direction [S1, unofficial].

**Data Structures:**
The method uses a 3D boolean voxel grid indexed by $(\theta, \alpha, \phi)$ where each voxel is 1 if inside geometry and 0 if outside [S1, unofficial]. The final VSV is stored in a 2D texture indexed by $(\theta, \alpha)$, where each texel packs 128 bits (4 channels × 32-bit uints) corresponding to the $\Phi$ axis [S1, unofficial].

**Coordinate Transformation to Epipolar Space:**
For each vertex, the position is transformed into epipolar coordinates $(\alpha, \theta, \phi)$ relative to the light direction [S1, unofficial]. Given eye-space light position ($esLPos$) and vertex position ($esVPos$):

$$
\vec{toLight} = \text{normalize}(esLPos)
$$

$$
\vec{toVert} = \text{normalize}(esVPos)
$$

$$
\vec{upVec} = \text{normalize}(\text{cross}(\vec{toLight}, \text{vec3}(0,0,-1)))
$$

$$
\vec{forwardVec} = \text{cross}(\vec{upVec}, \vec{toLight})
$$

$$
\alpha = \text{acos}(\text{dot}(\vec{toLight}, \vec{toVert}))
$$

$$
\theta = \text{atan}(\text{dot}(\vec{forwardVec}, \vec{toVert}), \text{dot}(\vec{upVec}, \vec{toVert}))
$$

$$
\phi = \text{acos}(\text{dot}(-\vec{toLight}, \text{normalize}(esVPos - esLPos)))
$$

Where $\alpha$ is the angle from the light direction, $\theta$ is the angle around the light axis, and $\phi$ is the angle from the light source [S1, unofficial].

**Steps:**
1.  **Voxelize geometry:** Voxelize the scene geometry into a 3D voxel grid in epipolar space, marking each voxel as 1 if inside geometry or 0 if outside [S1, unofficial]. This can be implemented via screen-space voxelization, conservative voxelization, or resampling a shadow map to epipolar space [S1, unofficial].
2.  **Parallel Scan:** Perform a parallel scan (prefix sum) along the light axis ($\alpha$ axis) using a bitwise OR operator to create the VSV, propagating occlusion along the light ray [S1, unofficial].
3.  **Lookup:** Lookup visibility at every pixel in the desired application; each lookup returns a row of visibility values corresponding to samples along the view ray [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Standard vector helpers
def vec3(x, y, z): return (x, y, z)
def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def normalize(v):
    l = math.sqrt(dot(v, v))
    return (v[0]/l, v[1]/l, v[2]/l)

# Helper definitions to replace undefined names
def zeros(shape, dtype=bool):
    if len(shape) == 1: return [False] * shape[0]
    if len(shape) == 2: return [[False] * shape[1] for _ in range(shape[0])]
    if len(shape) == 3: return [[[False] * shape[2] for _ in range(shape[1])] for _ in range(shape[0])]

def map_to_index(value, min_val, max_val, bins):
    idx = int(math.floor((value - min_val) / (max_val - min_val) * bins))
    return max(0, min(idx, bins - 1))

# atan is replaced by math.atan2(y, x)
def voxelize_geometry(vertices, esLPos, theta_bins, alpha_bins, phi_bins):
    VoxelGrid = zeros((theta_bins, alpha_bins, phi_bins), dtype=bool)
    for vertex in vertices:
        esVPos = vertex.position
        toLight = normalize(esLPos)
        toVert = normalize(esVPos)
        upVec = normalize(cross(toLight, vec3(0, 0, -1)))
        forwardVec = cross(upVec, toLight)
        alpha = math.acos(dot(toLight, toVert))
        theta = math.atan2(dot(forwardVec, toVert), dot(upVec, toVert))
        phi = math.acos(dot(-toLight, normalize(vec3(esVPos[0]-esLPos[0], esVPos[1]-esLPos[1], esVPos[2]-esLPos[2]))))
        theta_idx = map_to_index(theta, -math.pi, math.pi, theta_bins)
        alpha_idx = map_to_index(alpha, 0, math.pi, alpha_bins)
        phi_idx = map_to_index(phi, 0, math.pi, phi_bins)
        VoxelGrid[theta_idx][alpha_idx][phi_idx] = True
    return VoxelGrid

def parallel_scan_or(grid, axis):
    # Performs prefix OR along the specified axis (0=theta, 1=alpha, 2=phi)
    if axis == 1: # Scan along alpha
        for t in range(len(grid)):
            for p in range(len(grid[0][0])):
                acc = False
                for a in range(len(grid[0])):
                    acc = acc or grid[t][a][p]
                    grid[t][a][p] = acc
    return grid

def create_vsv(VoxelGrid, theta_bins, alpha_bins, phi_bins):
    VSV = zeros((theta_bins, alpha_bins), dtype=list)
    VoxelGrid = parallel_scan_or(VoxelGrid, axis=1)
    for t in range(theta_bins):
        for a in range(alpha_bins):
            packed = [0, 0, 0, 0] # 4 uint32s for RGBA
            for p in range(phi_bins):
                if VoxelGrid[t][a][p]:
                    channel = p // 32
                    bit = p % 32
                    packed[channel] |= (1 << bit)
            VSV[t][a] = packed
    return VSV

def lookup_visibility(VSV, theta, alpha, phi_bins):
    theta_idx = map_to_index(theta, -math.pi, math.pi, len(VSV))
    alpha_idx = map_to_index(alpha, 0, math.pi, len(VSV[0]))
    texel = VSV[theta_idx][alpha_idx]
    visibility = []
    for p in range(phi_bins):
        channel = p // 32
        bit = p % 32
        visibility.append(bool(texel[channel] & (1 << bit)))
    return visibility
```

**Parameters:**
*   **Texture Storage:** Each texel in the 2D GPU texture stores 128 binary visibility samples in a 32-bit uint RGBA texture, representing samples in the $\Phi$ direction [S1, unofficial].
*   **Grid Resolution:** Example resolution is 512 × 2048 × 512 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Aliasing:** Aliasing occurs near singularities, specifically when geometry is seen occluding the light or seen behind the light [S1, unofficial].
*   **Singularities:** Voxelization methods require fixes to handle epipolar singularities, particularly for screen-space and conservative voxelization approaches [S1, unofficial].
*   **Watertight Models:** Screen-space voxelization requires watertight models [S1, unofficial].
*   **Resampling Alternative:** Resampling a shadow map to epipolar space naively handles all singularities and is blazing fast [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The parallel scan decreases roughly linearly in size [S1, unofficial].
*   **Memory Complexity:** The VSV is stored in a 2D texture where each texel stores 128 bits of data [S1, unofficial].
*   **Measured Performance:** On a GeForce 580 GTX with a 512 × 2048 × 512 voxel volume:
    *   Voxelization: 3.1 ms, Parallel scan: 2.7 ms, Other rendering: 3.5 ms [S1, unofficial].
    *   Voxelization: 1.4 ms, Parallel scan: 2.7 ms, Other rendering: 1.9 ms [S1, unofficial].
    *   Voxelization: 1.9 ms, Parallel scan: 2.7 ms, Other rendering: 2.6 ms [S1, unofficial].
    *   Voxelization: 2.0 ms, Parallel scan: 2.7 ms, Other rendering: 2.1 ms [S1, unofficial].
    *   Shadow map comparison: 0.3 ms [S1, unofficial].
*   **Strengths:** Decouples shadow volume fill rate from geometric complexity and screen resolution; provides cache-coherent lookups [S1, unofficial].
*   **Limitations:** Aliasing near singularities; requires fixes for epipolar singularities in certain voxelization methods [S1, unofficial].
*   **When to use:** Volumetric lighting when integrating scattering with shadows [S1, unofficial].

## Background
Voxelized Shadow Volumes were proposed by Chris Wyman from the Department of Computer Science, University of Iowa [S1, unofficial]. The technique was presented at the High Performance Graphics conference in 2011 [S1, unofficial]. It addresses the problem of visibility queries in volumes, specifically for volumetric lighting where scattering is integrated with shadows [S1, unofficial]. Previous methods like shadow maps and shadow volumes were designed for surfaces and suffer from poor cache coherence or high fill rate requirements when applied to volumes [S1, unofficial].

## Sources
[S1] Voxelized Shadow Volumes, https://www.highperformancegraphics.org/previous/www_2011/media/Papers/HPG2011_Papers_Wyman.pdf, fetched 2026-10-31 (unofficial)
