# Splat Data Buffer Layout
Also called: SplatData Layout, Structure-of-Arrays Splat Storage

## Overview
This method defines the memory layout for storing $N$ 3D Gaussian splats as a collection of contiguous, homogeneous arrays (Structure-of-Arrays) [S1, unofficial]. It solves the problem of efficiently transferring per-primitive attributes from high-level scene objects to GPU-ready buffers for rendering and optimization [G]. It builds on the shared principles of the parent family [6235-data-layout-and-storage.md].

## How it works
**Inputs:** A collection of $N$ Gaussian splats, each containing position, scale, rotation, opacity, and spherical harmonic coefficients [S1, unofficial].
**Outputs:** Five contiguous `FloatBuffer` instances (or equivalent flat arrays) containing the raw float data [S1, unofficial].

**Data Structures:**
The attributes are stored in separate buffers with the following layouts [S1, unofficial]:
1. **Positions:** Size $N \times 3$. Stores $(x, y, z)$ coordinates.
2. **Scales:** Size $N \times 3$. Stores linear scale values [S1, unofficial].
3. **Rotations:** Size $N \times 4$. Stores quaternions in scalar-last order $(x, y, z, w)$ [S1, unofficial].
4. **Opacities:** Size $N$. Stores scalar opacity values.
5. **Spherical Harmonics (SH):** Size $N \times \text{shDimensions} \times 3$. Stores SH coefficients, where $\text{shDimensions}$ is the number of coefficients per channel [G].

**Indexing Formulas:**
For attribute buffers, the index for the $c$-th component of the $i$-th splat is:
$$ \text{index} = i \times \text{stride} + c $$
where $\text{stride}$ is $3$ for positions and scales, $4$ for rotations, and $1$ for opacities [S1, unofficial].
For SH coefficients in a unified flat buffer, the index is:
$$ \text{index} = (i \times \text{shDimensions} + d) \times 3 + c $$
where $i \in \{0, \dots, N-1\}$, $d \in \{0, \dots, \text{shDimensions}-1\}$, and $c \in \{0, 1, 2\}$ represents the RGB channel [G].

**Log-Scale Storage:**
Scales are stored as linear values in the buffer [S1, unofficial]. The parent family principle notes that scales are typically stored internally in log-space, requiring conversion to linear before buffer population [G]. A minimum epsilon floor must be applied before taking the logarithm to prevent numerical underflow when scales are near zero [G].

**Rotation Quaternion Ordering:**
Rotations are stored as 4-component quaternions in scalar-last order $(x, y, z, w)$ [S1, unofficial]. Quaternions must be normalized to unit length after optimization steps to maintain valid rotation representations [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_splat_buffers(splats: List[Splat]) -> Dict[str, List[float]]:
    """
    Converts a list of Splat objects into contiguous flat buffers.
    Returns a dictionary with keys: 'positions', 'scales', 'rotations', 'opacities', 'sh'.
    """
    n = len(splats)
    sh_dimensions = splats[0].sh_dimensions if splats else 0
    
    # Pre-allocate buffers
    positions = [0.0] * (n * 3)
    scales = [0.0] * (n * 3)
    rotations = [0.0] * (n * 4)
    opacities = [0.0] * n
    sh_coeffs = [0.0] * (n * sh_dimensions * 3)
    
    for i, s in enumerate(splats):
        # 1. Positions (x, y, z)
        positions[i * 3 + 0] = s.position.x
        positions[i * 3 + 1] = s.position.y
        positions[i * 3 + 2] = s.position.z
        
        # 2. Scales (x, y, z) - stored as linear values in the buffer
        scales[i * 3 + 0] = s.scale.x
        scales[i * 3 + 1] = s.scale.y
        scales[i * 3 + 2] = s.scale.z
        
        # 3. Rotations (scalar-last quaternion: x, y, z, w)
        rotations[i * 4 + 0] = s.rotation.x
        rotations[i * 4 + 1] = s.rotation.y
        rotations[i * 4 + 2] = s.rotation.z
        rotations[i * 4 + 3] = s.rotation.w
        
        # 4. Opacity
        opacities[i] = s.opacity
        
        # 5. Spherical Harmonics (shDimensions coefficients * 3 RGB channels)
        # Layout: (i * shDimensions + d) * 3 + c
        for d in range(sh_dimensions):
            for c in range(3):
                sh_coeffs[(i * sh_dimensions + d) * 3 + c] = s.sh_coeffs[d][c]
                
    return {
        'positions': positions,
        'scales': scales,
        'rotations': rotations,
        'opacities': opacities,
        'sh': sh_coeffs
    }
```

## Subtopics

### [Splat Data Encoding & Disabled Splat Detection](7028-splat-data-encoding-disabled-splat-detection.md)
This method defines the binary encoding scheme for 3D Gaussian splats and provides the logic to detect disabled splats during spatial queries and sorting. It solves the problem of efficiently filtering out inactive or merged Gaussians without allocating separate boolean flags or requiring complex metadata lookups. It is distinct from standard active/inactive flags by embedding the status directly into the data payload's bit pattern, allowing the renderer to treat disabled splats as invalid data during coordinate extraction. This builds on [Splat Data Buffer Layout](5568-splat-data-buffer-layout.md).

### Unified Parameter Layout and SSD Blocking
A logical layout for all learnable per-Gaussian attributes stored out-of-core on SSD, organized into contiguous spatial blocks to improve I/O efficiency and spatial locality [S2, unofficial]. Morton-sort Gaussians by the codes of their centers before blocking to ensure spatially nearby Gaussians map to nearby indices and blocks [S2, unofficial]. The logical layout is $\Theta \in \mathbb{R}^{N \times D}$ with $D=59$ under standard degree-3 SH parameterization [S2, unofficial]. Blocks are defined as $\text{Block}(k) := \Theta[kB : (k+1)B], \quad k \in \{0, \dots, K-1\}$, where $K = \lceil N/B \rceil$ and block size $B=4096$ [S2, unofficial]. With fp32 parameters, each full block has a payload of $4096 \times 59 \times 4$ bytes (236 contiguous 4 KB pages, ~944 KiB) [S2, unofficial]. After initialization, the owner block of each Gaussian is fixed; center updates during training change position but do not migrate or duplicate the primitive across blocks [S2, unofficial]. Bounds are conservatively refreshed, allowing neighboring block bounds to overlap, but each Gaussian remains uniquely owned and rasterized exactly once [S2, unofficial].

## Operating characteristics
**Time Complexity:** $O(N)$ to populate buffers, where $N$ is the number of splats [G].
**Memory Complexity:** $O(N \times (3 + 3 + 4 + 1 + 3 \times \text{shDimensions}))$ floats [G]. For $\text{shDimensions}=15$, this is $16N$ floats; for $\text{shDimensions}=59$, this is $60N$ floats [G].
**Strengths:** Structure-of-Arrays (SoA) layout is cache-friendly for GPU rendering kernels that access single attributes across many splats (e.g., reading all positions for projection) [G]. It simplifies direct memory mapping to GPU textures or buffers [G].
**Limitations:** Not ideal for CPU-side operations that require all attributes of a single splat at once (e.g., spatial hashing or Morton coding), as data is scattered across multiple buffers [G]. This motivates variants like Unified Parameter Layout [S2, unofficial].
**When to use:** Standard GPU rendering pipelines and differentiable training where attribute-wise parallelism is preferred [G].
**When not to use:** Out-of-core storage or CPU-side spatial indexing where locality of all attributes per splat is critical [G].

## Background
This layout is derived from the implementation details of the JSplat library [S1, unofficial], which provides a Java-based reference for 3D Gaussian Splatting data structures. It aligns with the general 3DGS primitive representation where attributes are separated for efficient GPU upload [G]. The log-scale storage and scalar-last quaternion ordering are common conventions in graphics libraries to ensure numerical stability and compatibility with standard math libraries [G].

## Sources
[S1] JSplat, https://github.com/javagl/JSplat, fetched 2026-10-30 (unofficial)
[S2] TideGS: Scalable Training of Over One Billion 3D Gaussian Splatting Primitives via Out-of-Core Optimization, https://doi.org/10.48550/arxiv.2605.20150, fetched 2026-10-26 (unofficial)
