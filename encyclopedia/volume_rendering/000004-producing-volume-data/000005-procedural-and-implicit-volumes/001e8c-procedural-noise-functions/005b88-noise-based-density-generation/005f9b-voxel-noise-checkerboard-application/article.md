# Voxel Noise/Checkerboard Application

Also called: Checker Pattern, Checkerboard Cell Noise, Procedural Voxel Noise, checker

## Overview
Voxel Noise/Checkerboard Application generates a deterministic, binary 3D checkerboard pattern by evaluating the parity of the sum of integer grid coordinates derived from a scaled input position [S1, unofficial]. It serves as a high-frequency, low-cost procedural density or material mask, providing sharp, discontinuous transitions between cells [S1, unofficial]. Unlike smooth gradient noise methods, this approach relies on discrete integer arithmetic to switch between two states [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D query position $\mathbf{P} = (x, y, z)$ and a frequency scale factor $s$ [S1, unofficial].
*   **Output:** A scalar value $V \in \{-1.0, 1.0\}$ representing the checkerboard state [S1, unofficial].

**Data Structures:**
No complex data structures are required; the method relies on integer arithmetic on the input coordinates [S1, unofficial].

**Steps:**
1.  **Scale and Integerize:** Compute the integer grid coordinates $(i_x, i_y, i_z)$ by scaling the input position by the frequency $s$ and truncating to integers [S1, unofficial].
    $$ i_x = \lfloor x \cdot s \rfloor, \quad i_y = \lfloor y \cdot s \rfloor, \quad i_z = \lfloor z \cdot s \rfloor $$
2.  **Compute Parity:** Calculate the sum of the integer coordinates [S1, unofficial].
    $$ S = i_x + i_y + i_z $$
3.  **Determine State:** Return the binary value based on the parity of $S$ [S1, unofficial].
    $$ V = \begin{cases} 1.0 & \text{if } S \pmod 2 == 0 \\ -1.0 & \text{if } S \pmod 2 \neq 0 \end{cases} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxel_checkerboard(pos: tuple, scale: float) -> float:
    # Step 1: Scale and integerize coordinates
    ix = math.floor(pos[0] * scale)
    iy = math.floor(pos[1] * scale)
    iz = math.floor(pos[2] * scale)
    
    # Step 2: Compute parity
    coord_sum = ix + iy + iz
    
    # Step 3: Return binary value based on parity
    if coord_sum % 2 == 0:
        return 1.0
    return -1.0
```

**Parameters:**
*   `scale` (float): Frequency multiplier [S1, unofficial].
*   `pos` (float3): Input 3D position [S1, unofficial].
*   `seed` (int): Unused in this function [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Discontinuities:** The function is discontinuous at integer boundaries [S1, unofficial].
*   **Zero Scale:** Guard against `scale <= 0` to prevent infinite scaling or division by zero [G].

## Subtopics

### Terrain Voxel Shader
A spatial shader that decodes terrain material IDs from vertex colors and renders textured biome materials using Fractal Brownian Motion (FBM) noise for variation [S3, unofficial]. It uses vertex colors to store material IDs instead of separate texture lookups or uniform arrays, allowing per-vertex material variation [S3, unofficial].
*   **Parameters:** `texture_scale` (default 0.08), `terrain_brightness` (default 1.0), `texture_detail_strength` (default 0.65), `slope_darkening` (default 0.08), `large_variation_strength` (default 0.10) [S3, unofficial].
*   **Mechanism:** It employs a hash function for noise, value noise interpolation, and an FBM loop with 4 octaves to generate variation [S3, unofficial]. Material IDs for Grass, Clay, Stone, Iron, Path, Sand, Sulfur, and Volcanic Stone are decoded from vertex color channels [S3, unofficial].
*   **Comparison:** Unlike the pure binary checkerboard, this variant integrates noise for organic variation and uses vertex attributes for material selection, making it suitable for complex terrain rendering rather than simple binary masking [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample [G]. The operation involves basic arithmetic (multiplication, floor, addition, modulo) and a conditional branch [G].
*   **Memory Complexity:** $O(1)$ [G]. No lookup tables or textures are required for the basic checkerboard pattern [G].
*   **Strengths:** Extremely fast evaluation; deterministic; no memory bandwidth overhead [G].
*   **Limitations:** Discontinuous at integer boundaries [S1, unofficial].
*   **When to use:** When a sharp, grid-aligned binary pattern is needed [G].
*   **When not to use:** When smooth transitions or organic variation are required [G].

## Background
The checkerboard pattern is a fundamental concept in computer graphics and procedural generation [G]. The specific implementation described here, evaluating the parity of integer grid coordinates, is a standard technique for generating binary 3D checkerboards efficiently [S1, unofficial]. The integration of such patterns with vertex-colored material decoding represents a modern optimization in shader-based terrain rendering [S3, unofficial].

## Sources
[S1] Russoul/voxelized3d, https://github.com/Russoul/voxelized3d, fetched 2026-10-26 (unofficial)
[S2] aresrpg/aresrpg-engine, https://github.com/aresrpg/aresrpg-engine, fetched 2026-10-27 (unofficial)
[S3] TsokasGit/primitive-voxels-godot, https://github.com/TsokasGit/primitive-voxels-godot, fetched 2026-10-27 (unofficial)
