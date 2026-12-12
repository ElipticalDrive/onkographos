# Sine-based procedural voxel generation

Also called: Trigonometric voxel pattern

## Overview
Sine-based procedural voxel generation creates volumetric data by evaluating trigonometric functions against discrete voxel coordinates to determine occupancy and material properties [S1, unofficial].

## How it works
**Inputs:**
- `pos`: A 3D integer coordinate $(pos_x, pos_y, pos_z)$ representing the voxel position [S1, unofficial].
- `width`: The integer width of the repeating pattern block (domain size) [S1, unofficial].

**Outputs:**
- A voxel structure containing occupancy status, RGB color values scaled by position, and a constant alpha value [S1, unofficial].

**Data Structures:**
- The output is a single voxel element representing either an empty leaf or a valid voxel with color and alpha [S1, unofficial].

**Parameters:**
- `mod`: Derived constant, calculated as `width / 8` [S1, unofficial].
- `constant`: A `uint8_t` value set to `0x20` (32 decimal) used for color scaling [S1, unofficial].

**Steps:**
1. **Calculate Modulo:** Compute `mod = width / 8` [S1, unofficial].
2. **Normalize Coordinates:** Map the local position within the `mod` block to the range $[-1, 1]$ for geometric testing:
   $$xx = \left( (pos_x \pmod{mod}) \cdot \frac{2}{mod} \right) - 1$$
   $$yy = \left( (pos_y \pmod{mod}) \cdot \frac{2}{mod} \right) - 1$$
   $$zz = \left( (pos_z \pmod{mod}) \cdot \frac{2}{mod} \right) - 1$$ [S1, unofficial].
3. **Compute Radius:** Determine the radius of the active volume using a summed sine wave:
   $$radius = \left( \sin\left( \frac{pos_x}{mod} + \frac{pos_y}{mod} + \frac{pos_z}{mod} \right) \div 5 + 1 \right) \cdot 0.3$$ [S1, unofficial].
4. **Evaluate Occupancy:** The voxel is **empty** if either condition is true:
   - The normalized point lies outside the radius: $xx^2 + yy^2 + zz^2 > radius$ [S1, unofficial].
   - A secondary high-frequency sine test fails: $\sin\left( \frac{pos_x \cdot 16 + pos_y \cdot 20 + pos_z \cdot 30}{width} \right) < 0$ [S1, unofficial].
5. **Compute Color:** If the voxel is valid, calculate RGB components:
   $$r = \frac{pos_x}{mod} \cdot 0x20$$
   $$g = \frac{pos_y}{mod} \cdot 0x20$$
   $$b = \frac{pos_z}{mod} \cdot 0x20$$
   $$a = 255$$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sine_voxel_generation(pos_x: int, pos_y: int, pos_z: int, width: int) -> dict:
    """
    Generates a single voxel based on sine-based procedural rules.
    
    Args:
        pos_x, pos_y, pos_z: Integer coordinates of the voxel.
        width: The period width of the pattern.
        
    Returns:
        A dictionary with 'empty' (bool), 'color' (tuple), and 'alpha' (int).
    """
    # Step 1: Calculate mod
    mod = width / 8
    
    # Step 2: Normalize coordinates to [-1, 1]
    xx = ((pos_x % mod) * 2.0 / mod) - 1.0
    yy = ((pos_y % mod) * 2.0 / mod) - 1.0
    zz = ((pos_z % mod) * 2.0 / mod) - 1.0
    
    # Step 3: Compute radius
    # Source: sin((pos.x/mod + pos.y/mod + pos.z/mod)/5)
    arg_radius = (pos_x / mod + pos_y / mod + pos_z / mod) / 5.0
    radius = (math.sin(arg_radius) + 1.0) * 0.3
    
    # Step 4: Evaluate occupancy
    # Condition 1: Distance from origin in normalized space > radius (not squared)
    dist_sq = xx*xx + yy*yy + zz*zz
    
    # Condition 2: High frequency sine test
    arg_freq = (pos_x * 16 + pos_y * 20 + pos_z * 30) / width
    sine_test = math.sin(arg_freq)
    
    is_empty = (dist_sq > radius) or (sine_test < 0)
    
    if is_empty:
        return {"empty": True, "color": (0, 0, 0), "alpha": 0}
    
    # Step 5: Compute color
    constant = 0x20 # 32
    r = int((pos_x / mod) * constant)
    g = int((pos_y / mod) * constant)
    b = int((pos_z / mod) * constant)
    
    return {"empty": False, "color": (r, g, b), "alpha": 255}
```

## Subtopics

### [Procedural Tree Voxel Generation](4445-procedural-tree-voxel-generation.md)
Procedural Tree Voxel Generation is a method for creating volumetric tree structures by recursively branching segments represented as spheres of varying thickness. It adapts L-system principles to voxel space, where a single recursive rule generates complex, self-similar shapes by spawning sub-branches with random directional offsets and scaling factors. Unlike shape grammars that output basic shapes directly, this method requires interpreting the recursive production rules to draw voxelized primitives. Choose it when self-similar organic branching is needed [G]. [4445-procedural-tree-voxel-generation.md]

### [Simple Heightmap Voxel Generation](4649-simple-heightmap-voxel-generation.md)
Simple Heightmap Voxel Generation is a procedural method for creating voxel terrain meshes by mapping 2D grid coordinates to heights using deterministic sine and cosine functions. It replaces stochastic noise with deterministic trigonometric waves to ensure spatial continuity and predictable patterns. It differs from its sibling, Random Heightmap Terrain Generation, by using fixed trigonometric evaluation instead of random assignment. It is distinct from its parent by specifically implementing a 2D heightmap approach for terrain meshing rather than general 3D field evaluation. Choose it for predictable terrain generation [G]. [4649-simple-heightmap-voxel-generation.md]

### [Asymmetric Wing Stroke](5094-asymmetric-wing-stroke.md)
The Asymmetric Wing Stroke is a time-dependent function $p(t)$ that generates non-sinusoidal flapping or swimming motions for procedural volume rendering. It avoids the mechanical appearance of symmetric sine waves by mimicking biological "snap and coast" kinematics, where the power stroke is rapid and the recovery stroke is slow. It builds on this method and relates to Procedural Tree Voxel Generation and Simple Heightmap Voxel Generation. Choose it for biological motion simulation [G]. [5094-asymmetric-wing-stroke.md]

### Displacement Noise
Displacement Noise is a variant using harmonic trigonometric displacement to add organic or porous textures [S2, unofficial]. It evaluates the product of sines across all three axes scaled by amplitude and frequency [S2, unofficial].
**Formula:**
$$\text{noise} = amp \cdot \sin(freq \cdot x) \cdot \sin(freq \cdot y) \cdot \sin(freq \cdot z)$$ [S2, unofficial].
**Code:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def displacement_noise(p: list, freq: float, amp: float) -> float:
    """
    Computes harmonic trigonometric displacement noise.
    p: [x, y, z] coordinates.
    """
    return amp * math.sin(freq * p[0]) * math.sin(freq * p[1]) * math.sin(freq * p[2])
```

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
[S2] bhubbard/sdf-math-rs, https://github.com/bhubbard/sdf-math-rs, fetched 2026-10-27 (unofficial)
