# Texture Coordinate Margin Adjustment


## Overview
Texture Coordinate Margin Adjustment is a technique to fix white artifacts (empty texture spots) caused by rounding errors in shader texture lookups by modifying texture coordinates to add a small margin, preventing lookups outside the texture bounds [S1, unofficial]. It addresses the issue where floating-point precision errors cause sampled coordinates to fall just outside the valid $[0, 1]$ range, resulting in sampling from empty or undefined regions, particularly in voxel engines using large texture atlases [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Original texture coordinates $(u, v)$ for a fragment, typically in the range $[0, 1]$ [G].
- Output: Adjusted texture coordinates $(u', v')$ that include a safety margin [G].

**Data Structures:**
- No specific data structures are required. The adjustment is performed per-fragment in the shader [G].

**Steps:**
1. Define a small positive margin $\epsilon$ [G].
2. Calculate the adjusted coordinates:
   $$ u' = u \cdot (1 - 2\epsilon) + \epsilon $$
   $$ v' = v \cdot (1 - 2\epsilon) + \epsilon $$
   This formula maps the original $[0, 1]$ range to $[\epsilon, 1-\epsilon]$, effectively shrinking the valid coordinate space by $\epsilon$ on each side [G].
3. Use $(u', v')$ for texture sampling [G].

**Parameters:**
- $\epsilon$: The margin size. Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- Rounding errors in floating-point shader calculations can cause texture coordinates to map to 'empty' spots outside the valid texture area, resulting in white pixels, especially when using single large textures with multiple block textures [S1, unofficial].
- An alternative fix is to use recent GLSL versions with integer-based texture lookup methods to avoid floating-point rounding issues entirely [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adjust_texture_coordinates(u, v, epsilon):
    """
    Adjusts texture coordinates to add a margin for safety against rounding errors.
    
    Args:
        u (float): Original u coordinate in [0, 1].
        v (float): Original v coordinate in [0, 1].
        epsilon (float): Margin size.
        
    Returns:
        tuple: Adjusted (u', v') coordinates.
    """
    # Map [0, 1] to [epsilon, 1-epsilon]
    u_adjusted = u * (1.0 - 2.0 * epsilon) + epsilon
    v_adjusted = v * (1.0 - 2.0 * epsilon) + epsilon
    
    return u_adjusted, v_adjusted
```

## Subtopics

### [UV Contraction for Z-fighting Prevention](22185-uv-contraction-for-z-fighting-prevention.md)
UV Contraction is a mesh preprocessing technique that scales the UV coordinates of mesh vertices inward toward the center of their texture space to prevent sampling errors, such as seams, sparkly dots, or z-fighting artifacts, at texture boundaries. It specifically addresses issues arising in voxel rendering or when using texture atlases where texture sampling bleed occurs at the edges of individual atlas tiles. Unlike [Texture Coordinate Margin Adjustment](17488-texture-coordinate-margin-adjustment.md), which adds a margin to prevent lookups outside bounds, UV Contraction actively shrinks the UV footprint to stay safely within the valid texel region of the atlas.

### Texture Atlas Padding
Texture Atlas Padding is a texture atlas layout technique that adds a border of replicated boundary colors around each intended texture region to prevent GPU sampling errors from bleeding into adjacent regions [S2, unofficial]. It differs from UV contraction by modifying the texture image itself rather than the mesh UVs [S2, unofficial]. Both address the same root cause: GPU numerical error during texture sampling at boundaries [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per fragment [G].
- **Memory Complexity:** $O(1)$ [G].
- **Strengths:** Effective at eliminating white artifacts caused by rounding errors in voxel rendering [S1, unofficial].
- **Limitations:** This may not be the best solution, as floating-point values always require care regarding possible rounding problems [S1, unofficial].
- **When to use:** When using large texture atlases in voxel engines or similar applications where rounding errors cause sampling outside valid texture bounds [S1, unofficial].
- **When not to use:** When using integer-based texture lookup methods in modern GLSL, which can avoid these issues entirely [S1, unofficial].

## Background
The technique is discussed in the context of voxel engine development, specifically addressing artifacts seen in games like Minecraft that use large texture atlases [S1, unofficial]. It was proposed as a solution to white pixel artifacts caused by floating-point rounding errors in shader texture lookups [S1, unofficial]. An alternative solution mentioned is using integer-based texture lookup methods in recent GLSL versions [S1, unofficial].

## Sources
[S1] Voxel engine artifacts, https://gamedev.stackexchange.com/questions/51173/voxel-engine-artifacts, fetched 2026-10-26 (unofficial)
[S2] Z fighting with voxel rendering, https://github.com/godotengine/godot/issues/79081, fetched 2026-10-26 (unofficial)
