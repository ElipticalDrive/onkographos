# Voxel Material Classification

Also called: ClassifyVoxel, Transparent Material Check

## Overview
Voxel Material Classification determines the physical properties of a voxel's content (e.g., air, solid, liquid) to guide ray traversal and rendering logic. It solves the problem of distinguishing between opaque, transparent, and blocking materials during volume rendering. Unlike [Voxel Filled Check](1705-voxel-filled-check.md), which only verifies occupancy, this method interprets the material ID to decide if a ray should pass through, stop, or interact with the surface. It differs from [Voxel Solidity Check](3758-voxel-solidity-check.md) by explicitly handling liquids and air, and from [Voxel Filtering](4035-voxel-filtering.md) by returning a discrete semantic status rather than a filtered value.

## How it works
**Inputs and Outputs:**
*   Input: A packed voxel value (typically `uint32_t`) containing material information.
*   Output: A classification enum indicating the material type.

**Data Structures:**
*   **Voxel:** A 32-bit integer where material indices are packed. The exact bit layout for packing is delegated to a utility function `Utils::UnpackMaterial` [S2, unofficial].
*   **Classification Enum:** `CollisionSampleStatus` with values: `KnownAir`, `KnownSolid`, `KnownLiquid`, `UnknownBlocked` [S2, unofficial].

**Steps:**
1.  **Unpack Material:** Extract the material index `m` from the packed voxel using `Utils::UnpackMaterial(voxel)`. This returns a `uint8_t` material ID [S2, unofficial].
2.  **Check for Air:** If `m` corresponds to `Utils::Material::Air`, return `KnownAir` [S2, unofficial].
3.  **Check for Liquids:** If `m` corresponds to `Utils::Material::Water`, `Lava`, or `Oil`, return `KnownLiquid` [S2, unofficial].
4.  **Check for Transparency (Method A):** If the implementation follows the `voxelG` logic, return `true` (transparent) if `m` is in the range `[5, 12]` inclusive, or if `m == 18`, or if `m == 35` [S1, unofficial]. Note that Material 35 (`MAT_TURF`) is considered transparent because its blade cells are 90% air [S1, unofficial].
5.  **Default to Solid:** If none of the above conditions are met, return `KnownSolid` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def classify_voxel(voxel: uint32) -> str:
    # Unpack material index from packed voxel data
    # Implementation detail: Utils::UnpackMaterial handles the bit extraction [S2, unofficial]
    m = unpack_material(voxel)
    
    # Check for air
    if m == MATERIAL_AIR:
        return "KnownAir"
    
    # Check for liquids
    if m in [MATERIAL_WATER, MATERIAL_LAVA, MATERIAL_OIL]:
        return "KnownLiquid"
    
    # Check for transparency (voxelG specific logic)
    # Range [5, 12], plus specific indices 18 and 35 [S1, unofficial]
    if (5 <= m <= 12) or (m == 18) or (m == 35):
        return "Transparent"
        
    # Default case
    return "KnownSolid"
```

**Parameters:**
*   `MATERIAL_AIR`, `MATERIAL_WATER`, etc.: Enum constants defined by the specific engine or library [S2, unofficial].
*   Transparency thresholds: Material IDs 5-12, 18, 35 are hardcoded in `voxelG` [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The unpacking step relies on consistent bit-packing between the voxelizer and the renderer. Mismatched layouts will return incorrect classifications [S2, unofficial].
*   **Degenerate Input:** If `Utils::UnpackMaterial` fails or returns an undefined ID, the method defaults to `KnownSolid` (or `Transparent` in `voxelG` if the ID falls in the range), which may cause rendering artifacts if the ID is actually valid but unmapped [S1, S2, unofficial].

## Subtopics

### [Voxel Material Palette Generation](3076-voxel-material-palette-generation.md)
Voxel Material Palette Generation maps voxel occupancy values to physically based rendering (PBR) materials by packing material layer indices and flags into a compact lookup palette and a set of texture atlases. It solves the problem of efficiently assigning distinct PBR properties to the six faces of each voxel without the memory overhead of per-voxel material instances or the limitations of fixed-size splat maps. Unlike splat maps which are limited to a small number of textures (e.g., 5) and require complex chunk management, this method supports an unlimited number of materials per chunk by using a custom vertex attribute (material index) to query a global atlas.

### Transparent Glass Material
A voxel material type that supports refraction and light attenuation for transparent rendering [S3]. This variant extends basic transparency by adding optical properties, allowing rays to bend and lose intensity as they pass through the voxel, enabling realistic glass effects in voxel scenes [S3].

## Operating characteristics
*   **Time Complexity:** O(1) per voxel, as it involves a fixed number of comparisons and a single unpacking operation.
*   **Memory Complexity:** O(1) auxiliary memory, as it does not allocate new structures during classification.
*   **Strengths:** Extremely fast, suitable for real-time ray traversal where every cycle counts. Decouples material logic from geometry.
*   **Limitations:** The classification logic is often hardcoded to specific material IDs (e.g., 5-12, 18, 35), making it non-portable across different voxel engines or custom material sets without modification [S1, S2, unofficial].
*   **When to use:** Real-time voxel raymarching, collision detection in voxel worlds.
*   **When not to use:** When dynamic material assignment is required without recompilation, or when high-fidelity optical simulation (refraction) is needed (use Transparent Glass Material instead) [S3].

## Background
The concept of classifying voxel materials for ray traversal originated in voxel-based games and simulations where performance is critical. The specific logic for `voxelG` (materials 5-12, 18, 35) was documented in its source code [S1, unofficial]. The `CollisionSampleStatus` enum and utility-based unpacking approach were detailed in `voxelrender` [S2, unofficial]. The addition of "Glass" as a distinct material type with refraction capabilities was introduced in MagicaVoxel version 0.96.3 (August 15, 2015) [S3].

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S2] asajid2-cell/voxelrender, https://github.com/asajid2-cell/voxelrender, fetched 2026-10-27 (unofficial)
[S3] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
