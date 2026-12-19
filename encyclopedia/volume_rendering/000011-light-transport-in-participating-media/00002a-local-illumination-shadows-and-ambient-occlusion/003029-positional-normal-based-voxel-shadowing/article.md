# Positional & Normal-Based Voxel Shadowing


## Overview
Positional & Normal-Based Voxel Shadowing is a heuristic method for calculating per-face illumination multipliers in voxel-based environments without performing ray tracing or volume integration [S1, unofficial]. It solves the problem of flat, unlit voxel aesthetics by simulating directional shading using only the block's world coordinates, its material type, and the geometric normal of the visible face [S1, unofficial]. It differs from [Direct Illumination with Shadow Rays](2011-direct-illumination-with-shadow-rays.md) and [Shadow Ray Casting](2796-shadow-ray-casting.md) by avoiding expensive visibility tests along light vectors, and from [Volume Ambient Occlusion](17885-volume-ambient-occlusion.md) by computing shading per-face based on discrete block properties rather than integrating a continuous density field [S1, unofficial].

## How it works
The method evaluates a shadow multiplier for each visible face of a voxel block [S1, unofficial]. The input is the block's 3D integer position $\mathbf{p} = (x, y, z)$, the block type identifier $b$, and the face normal $\mathbf{n}$ (one of the six cardinal directions) [S1, unofficial]. The output is a scalar shadow multiplier $S \in [0, 1]$ [S1, unofficial].

### Data Structures
*   **Block Transparency Map:** A lookup table mapping block IDs to a transparency mode (e.g., `Opaque`, `Transparent`) [S1, unofficial].
*   **Face Normal Enum:** Six discrete directions: Top $(0,1,0)$, Bottom $(0,-1,0)$, Front $(0,0,1)$, Back $(0,0,-1)$, Right $(1,0,0)$, Left $(-1,0,0)$ [S1, unofficial][S3, unofficial].
*   **Shadow Intensity Parameter:** A scalar value $I_{\text{shadow}}$ applied when shadow conditions are met [S1, unofficial]. The exact value is not defined in the source [S1, unofficial].

### Algorithm Steps
1.  **Initialize:** Set shadow multiplier $S = 1.0$ [S1, unofficial].
2.  **Check Transparency:** Determine if block $b$ is opaque using the transparency map [S1, unofficial].
3.  **Evaluate Shadow Conditions:** Apply $S = I_{\text{shadow}}$ if the first matching condition in the following chain is true:
    *   **Depth Shadow:** If $y < -2$, the block is considered deep underground [S1, unofficial].
    *   **Procedural X-Shadow:** If $y \le 0$, $z \neq 0$, and $|x| \pmod{10} > 5$, apply shadow [S1, unofficial].
    *   **Procedural Z-Shadow:** If $y \le 0$, $x \neq 0$, and $|z| \pmod{14} > 7$, apply shadow [S1, unofficial].
    *   **Bottom Face Shadow:** If $\mathbf{n}$ is `Bottom` and the block is opaque, apply shadow [S1, unofficial].
4.  **Return:** Return $S$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Direction:
    TOP = (0, 1, 0)
    BOTTOM = (0, -1, 0)
    FRONT = (0, 0, 1)
    BACK = (0, 0, -1)
    RIGHT = (1, 0, 0)
    LEFT = (-1, 0, 0)

class TransparencyMode:
    OPAQUE = 0
    TRANSPARENT = 1

def get_shadow(block_pos: tuple, block_id: int, face_normal: tuple, 
               transparency_map: dict, shadow_intensity: float) -> float:
    """
    Calculate shadow multiplier for a voxel face.
    
    Args:
        block_pos: (x, y, z) integer coordinates of the block.
        block_id: Identifier for the block type.
        face_normal: The normal of the visible face as a 3-tuple.
        transparency_map: Lookup table mapping block_id to TransparencyMode.
        shadow_intensity: The multiplier applied when shadow conditions are met.
        
    Returns:
        Shadow multiplier S.
    """
    shadow = 1.0
    is_opaque = transparency_map.get(block_id) == TransparencyMode.OPAQUE
    
    # Condition 1: Depth shadow
    if block_pos[1] < -2:
        shadow = shadow_intensity
        
    # Condition 2: Procedural X-based shadow
    elif block_pos[1] <= 0 and block_pos[2] != 0 and abs(block_pos[0]) % 10 > 5:
        shadow = shadow_intensity
        
    # Condition 3: Procedural Z-based shadow
    elif block_pos[1] <= 0 and block_pos[0] != 0 and abs(block_pos[2]) % 14 > 7:
        shadow = shadow_intensity
        
    # Condition 4: Bottom face shadow
    elif face_normal == Direction.BOTTOM and is_opaque:
        shadow = shadow_intensity
        
    return shadow
```

### Edge Cases and Pitfalls
*   **Grass Blocks:** Blocks with ID 1 (grass) require an additional dirt face (ID 5) to be rendered when side faces are visible, handled before tint calculation to prevent visual artifacts [S1, unofficial].
*   **Modulo Arithmetic:** The procedural shadows rely on modulo operations with specific constants (10 and 14) [S1, unofficial]. These create periodic shadow patterns that may appear unnatural if not tuned to the expected view distance or block scale [S1, unofficial].
*   **Transparent Blocks:** Bottom faces of transparent blocks do not receive the bottom-face shadow multiplier, allowing light to pass through or reflect differently [S1, unofficial].

## Subtopics

### Noise-Driven Face Tinting
A variant that applies procedural color variation to faces [S1, unofficial]. It initializes a tint vector to $(1,1,1)$ and enables tinting for specific block/face combinations: grass sides (block 1, normal $\neq$ Bottom) and stone tops (block 6, normal = Top) [S1, unofficial]. It samples 2D noise at the block's $(x, z)$ coordinates, normalizes the result to $[0, 1]$, and linearly interpolates between a base color $\mathbf{c}_1 = (0.8, 0.7, 1.0)$ and a target color $\mathbf{c}_2 = (0.0, 1.0, 1.0)$ [S1, unofficial]. The final tint is the product of the interpolated color and the shadow multiplier $S$ [S1, unofficial].

### Depth-based Colored Halos (Summed Area Tables)
A method using summed area tables (SATs) to simulate ambient occlusion and generate depth-based colored halos around structures during ray casting [S2, unofficial]. Unlike the discrete face-based shadowing of the parent method, this approach filters seeds from a previous stage to generate halos, providing contextual cues for depth perception in Maximum Intensity Projections (MIP) [S2, unofficial].

### Cube World Face Shading
A static face shading model extracted from the original Cube.exe shader bytecode [S3, unofficial]. It assigns a fixed brightness multiplier to each of the six face normals, simulating directional sunlight and ambient light without positional checks [S3, unofficial]. The multipliers are: Top $(0,1,0): 1.00$, Front $(0,0,1): 0.80$, Back $(0,0,-1): 0.65$, Right $(1,0,0): 0.75$, Left $(-1,0,0): 0.75$, Bottom $(0,-1,0): 0.20$ [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Not given in the sources. [G]
*   **Limitations:** Not given in the sources. [G]
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
The method originates from voxel rendering implementations in indie game development, specifically noted in the `Cubic-Grid_Voxel_Renderer` repository [S1, unofficial]. It draws inspiration from early voxel games like Cube, which used simple face-based lighting multipliers to give depth to blocky environments [S3, unofficial]. The positional conditions (depth threshold, modulo patterns) simulate environmental factors like underground darkness and procedural variation [S1, unofficial].

## Sources
[S1] rarefushion/Cubic-Grid_Voxel_Renderer, https://github.com/rarefushion/Cubic-Grid_Voxel_Renderer, fetched 2026-10-27 (unofficial)
[S2] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S3] RainArcanjo/CubWrldJS, https://github.com/RainArcanjo/CubWrldJS, fetched 2026-10-27 (unofficial)
