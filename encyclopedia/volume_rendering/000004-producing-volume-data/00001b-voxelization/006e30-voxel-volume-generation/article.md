# Voxel Volume Generation
Also called: Compute Kernel Voxel Generation, Procedural Voxel Volume Generation

## Overview
Voxel Volume Generation computes voxel values by evaluating a procedural generation graph or function at specific world-space coordinates, typically dispatched as a GPU compute kernel [S1, unofficial]. It differs from rasterization or carving methods by defining the volume through mathematical or script-based evaluation rather than geometric intersection or image projection [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `numberOfVoxels`: A `uint3` defining the grid dimensions $(N_x, N_y, N_z)$ [S1, unofficial].
    *   `voxelSpacing`: A `float` defining the physical size of a single voxel [S1, unofficial].
    *   `voxelVolumeToWorldSpaceOffset`: A `float3` defining the translation from the voxel volume's local center to world space [S1, unofficial].
    *   `generationGraph`: An external function or shader script that takes a world position and returns a voxel structure [S1, unofficial][S2].
*   **Outputs:**
    *   `voxelVolume`: A `RWStructuredBuffer<PackedVoxel>` storing the resulting voxel data [S1, unofficial].

**Data Structures:**
*   **PackedVoxel:** The exact field layout is not detailed in the sources, but it is stored in a 1D structured buffer [S1, unofficial].
*   **Indexing:** The 3D coordinate $(x, y, z)$ maps to a 1D array index using row-major storage where X is the fastest varying dimension [S1, unofficial]:
    $$ \text{index} = x + y \cdot N_x + z \cdot (N_x \cdot N_y) $$
    In vector notation:
    $$ \text{index} = \text{dot}(\text{coordinate}, \text{uint3}(1, N_x, N_x \cdot N_y)) $$

**Coordinate Transformation:**
The method converts the discrete voxel ID to a continuous world position before evaluation [S1, unofficial]:
1.  **Voxel to Local Space:** The voxel ID (integer coordinate) converts to a local space position centered at the origin [S1, unofficial]:
    $$ \text{localPosition} = \text{voxelSpacing} \cdot (\text{voxelID} - 0.5 \cdot (\text{numberOfVoxels} - 1.0)) $$
    The source code passes `position = 0.0f` implicitly or explicitly in the call, effectively centering the volume at the origin of the voxel volume space before applying the world offset [S1, unofficial].
2.  **Local to World Space:**
    $$ \text{worldPosition} = \text{localPosition} + \text{voxelVolumeToWorldSpaceOffset} $$

**Algorithm Steps:**
1.  Dispatch the `GenerateVoxelVolume` compute kernel with thread groups of size $[4, 4, 4]$ [S1, unofficial].
2.  Each thread identifies its voxel using `SV_DispatchThreadID` (denoted as `voxelID`) [S1, unofficial].
3.  Check if the coordinate is within bounds using `IsOutOfVoxelVolumeBounds(voxelID)` [S1, unofficial].
4.  If out of bounds, return immediately [S1, unofficial].
5.  Calculate `worldPosition` using the transformation formulas [S1, unofficial].
6.  Evaluate the procedural generation graph at `worldPosition` to obtain a voxel [S1, unofficial].
7.  Store the resulting voxel in the structured buffer at the calculated index [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper definitions required by the kernel
class PackedVoxel:
    def __init__(self, density=0.0, color=(0,0,0), material=0):
        self.density = density
        self.color = color
        self.material = material

def EvaluateGenerationGraph(worldPosition):
    # Implementation not given in sources.
    # In practice, this evaluates a procedural graph or shader script.
    return PackedVoxel(density=1.0, color=(0.5, 0.5, 0.5), material=1)

# Kernel Entry Point
def GenerateVoxelVolume(voxelID, numberOfVoxels, voxelSpacing, 
                        voxelVolumeToWorldSpaceOffset, voxelVolume):
    # 1. Bounds Check
    if voxelID.x >= numberOfVoxels.x or \
       voxelID.y >= numberOfVoxels.y or \
       voxelID.z >= numberOfVoxels.z:
        return

    # 2. Convert Voxel ID to Local Space (Centered)
    localPosition = voxelSpacing * (voxelID - 0.5 * (numberOfVoxels - 1.0))

    # 3. Convert to World Space
    worldPosition = localPosition + voxelVolumeToWorldSpaceOffset

    # 4. Evaluate Procedural Graph
    voxel = EvaluateGenerationGraph(worldPosition)

    # 5. Calculate 1D Index (Row-major, X fastest)
    index = voxelID.x + voxelID.y * numberOfVoxels.x + voxelID.z * (numberOfVoxels.x * numberOfVoxels.y)

    # 6. Store Result
    voxelVolume[index] = voxel
```

**Parameters and Edge Cases:**
*   **Thread Group Size:** Fixed at $[4, 4, 4]$ in the reference implementation [S1, unofficial].
*   **Boundary Conditions:** The bounds check prevents out-of-bounds memory access [S1, unofficial].
*   **Generation Graph:** The specific implementation of `EvaluateGenerationGraph` is user-defined and external to the kernel [S1, unofficial].

## Subtopics

### [Voxel Generation Graph](23601-voxel-generation-graph.md)
The Voxel Generation Graph is a stack-based evaluation system for generating voxel data (value, gradient, and material) at a specific 3D position by executing a sequence of node operations defined in a global buffer. It solves the problem of procedural voxel generation by allowing complex volumetric functions to be composed from atomic primitives (noise, transforms, CSG) in a linear, executable graph. It is distinct from direct shader-based evaluation because it decouples the logical structure of the volume definition from the evaluation loop, enabling dynamic modification of voxel properties via CSG operations and material assignment at runtime.

### Voxel Shader
A GLSL-based scripting system within MagicaVoxel that generates custom voxel volumes through iterative shader execution [S2]. It allows for dynamic, procedural generation using a console command interface (`xs [shader name] [args...]`) [S2]. Unlike the general compute kernel approach which evaluates a static graph per voxel, Voxel Shader supports iterative refinement and frame-based animation [S2].
*   **Parameters:**
    *   `iFrame`: Current frame index [S2].
    *   `iNumFrames`: Total number of frames [S2].
    *   `iIter`: Current iteration index [S2].
    *   `iRand`: A `vec4` random number updated every iteration and frame [S2].
*   **Execution:**
    *   Iteration count is specified via the `-n` flag (e.g., `xs -n 8 [shaderName]`) [S2].
    *   Frame targeting uses `-prev` (previous frame) or `-cur` (current frame) flags, defaulting to `-prev` [S2].
*   **When to choose:** Use when dynamic, animated, or interactive procedural generation is required within a voxel editor context, rather than static pre-computed volumes [S2].

## Operating characteristics
*   **Time Complexity:** $O(N_x \cdot N_y \cdot N_z)$, as every voxel in the defined domain is evaluated exactly once [S1, unofficial].
*   **Memory Complexity:** $O(N_x \cdot N_y \cdot N_z)$ for the output buffer [S1, unofficial].
*   **Performance:** Highly parallelizable on GPU via compute shaders [S1, unofficial]. Performance is limited by the complexity of the `EvaluateGenerationGraph` function rather than geometric intersection tests [S1, unofficial].
*   **Strengths:** Supports large domains without explicit mesh storage; easily animatable via shader inputs [S2]; avoids rasterization or marching cubes preprocessing [S1, unofficial].
*   **Limitations:** Requires a procedural definition (function or shader) for the volume; cannot directly represent arbitrary static mesh geometry without a complex implicit function [S1, unofficial].
*   **When to use:** Procedural content generation, animated volumes, or when the volume definition is mathematical rather than geometric [S1, unofficial][S2].

## Background
The method originates from GPU-based procedural voxel generation techniques, specifically implemented in the open-source project "Voxels" by Tantenfisch [S1, unofficial]. It leverages DirectX Compute Shaders (`[numthreads(4, 4, 4)]`) to map world-space positions to voxel values via a generation graph [S1, unofficial]. A related implementation exists in MagicaVoxel as "Voxel Shader," introduced in version 0.97.1 (Feb 15, 2016), which uses GLSL for iterative volume generation [S2].

## Sources
[S1] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
[S2] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
