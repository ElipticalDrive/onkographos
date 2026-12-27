# Skewed Memory Organization for Conflict-Free Ray Access

Also called: Cube-4 Skewed Memory, Linear Skewing Scheme, Skewed Memory Organization with Barrel Shifting, Skewing Memory Schemes, VolumePro Memory Skewing

## Overview
Skewed memory organization is a hardware-level memory layout strategy for dense volume grids that guarantees conflict-free, simultaneous access to a full ray (beam) of voxels in a single memory cycle [S1][S2, book]. It solves the memory bank contention problem inherent in parallel volume rendering by distributing voxels such that any viewing direction accesses exactly one voxel from each memory module [S1][S2, book]. Unlike [Cubic Addressing Scheme](7285-cubic-addressing-scheme.md) which may rely on complex addressing logic or [Eight Logical Memories Architecture](7287-eight-logical-memories-architecture.md) which duplicates memory, skewed organization uses a linear modular mapping to ensure that adjacent voxels along a ray reside in adjacent or distinct memory banks, enabling high-bandwidth parallel fetch [S1][S2, book][S4, unofficial].

## How it works
The method maps 3D voxel coordinates $(x, y, z)$ to memory modules (banks) using a linear skewing function [S4, unofficial]. The core principle is that for any valid ray direction, the mapping ensures that no two voxels in the ray map to the same memory module [S1][S2, book].

### Inputs and Outputs
*   **Input:** Voxel coordinates $(x, y, z)$ in a volume of resolution $n \times n \times n$ (or $n' \times n' \times n'$ for arbitrary directions) [S1][S2, book].
*   **Output:** Memory module index $k$ and internal address within that module [S1][S4, unofficial].

### Data Structures and Layout
The volume memory is divided into $n$ (or $C$) distinct memory modules [S1][S4, unofficial].
*   **Module Count:** $n$ for orthogonal systems or $C$ for general Cube-4 systems where $N$ is a multiple of $C$ [S1][S4, unofficial].
*   **Voxel Storage:** Each module stores a subset of voxels; in the basic scheme, each module holds $n^2$ voxels [S1].
*   **Miniblock Variant:** Voxels are grouped into $2 \times 2 \times 2$ miniblocks for SDRAM burst access [S3, S5, unofficial].

### Formulas and Mapping

#### 1. Orthogonal Skewing
For beams parallel to the primary axes ($\pm x, \pm y, \pm z$), the module index $k$ for a voxel $(x, y, z)$ is:
$$ k = (x + y + z) \pmod n $$
where $0 \le x, y, z, k < n$ [S1][S2, book].

The internal address $(i, j)$ within module $k$ is:
$$ i = x $$
$$ j = y $$
[G] The $z$ coordinate is implicit in the bank selection or handled by the local addressing unit during beam traversal [S1][S2, book].

#### 2. De-mapping for Orthogonal Rays
To retrieve the voxel beam parallel to the $+x$ axis (where $y=y_0, z=z_0$) from bank $k$, the position index $D_z$ along the beam is:
$$ D_z = [k - (y_0 + z_0) \bmod n] $$
[G] This formula assumes the beam starts at $x=0$. The local address unit of the bank increments or decrements the bank index by 1 modulo $n$ when moving to the next beam in the viewing process, avoiding arithmetic during rendering [S2, book].

#### 3. Arbitrary Direction Skewing (Linear Skewing Scheme)
For non-orthographic directions, a generalized linear skewing scheme is used:
$$ k = (ax + by + cz) \bmod n' $$
where $0 \le k, x, y, z < n' - 1$ [S2, book].
Parameters $a, b, c, n'$ are selected to guarantee conflict-free access for desired directions [S2, book].
*   **Example:** $k = (5x + 2y + z) \bmod 517$ provides conflict-free access to 26 parallel directions [S2, book].

#### 4. Cube-4 Skewed Memory Mapping
In the Cube-4 architecture, unskewed space $(x, y, z)$ is mapped to skewed space $(i, r, s)$:
$$ i = (x + y + z) \bmod N $$
$$ r = y $$
$$ s = z $$
Given $C$ memory modules (where $N$ is a multiple of $C$), a voxel $(i, r, s)$ maps to:
*   **Module Number:** $i \bmod C$
*   **Internal Address:** $\lfloor i/C \rfloor + r \cdot \frac{N}{C} + s \cdot \frac{N^2}{C}$ [S4, unofficial]

#### 5. Miniblock Skewing (VolumePro)
Voxels are stored in $2 \times 2 \times 2$ miniblocks [S3, S5, unofficial]. The miniblock at position $(x, y, z)$ is assigned to module $k$:
$$ k = \left( \lfloor \frac{x}{2} \rfloor + \lfloor \frac{y}{2} \rfloor + \lfloor \frac{z}{2} \rfloor \right) \pmod 4 $$
[G] This ensures that rendering pipelines have access to four adjacent miniblocks in any of the three slice orientations [S3, S5, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def map_voxel_to_module(x, y, z, n, method="orthogonal", a=5, b=2, c=1, n_prime=517, N=None, C=None):
    """
    Maps a voxel (x, y, z) to a memory module index k.
    
    Args:
        x, y, z: Voxel coordinates.
        n: Resolution dimension (or modulus n').
        method: "orthogonal", "arbitrary", "cube4", or "miniblock".
        a, b, c, n_prime: Coefficients for arbitrary skewing.
        N, C: Architectural constants for Cube-4 (N is a multiple of C).
        
    Returns:
        k: Memory module index.
    """
    if method == "orthogonal":
        return (x + y + z) % n
    elif method == "arbitrary":
        return (a * x + b * y + c * z) % n_prime
    elif method == "cube4":
        if N is None or C is None:
            raise ValueError("N and C required for cube4")
        i = (x + y + z) % N
        return i % C
    elif method == "miniblock":
        return ((x // 2) + (y // 2) + (z // 2)) % 4
    else:
        raise ValueError("Unknown method")

def get_internal_address_cube4(x, y, z, N, C):
    """
    Calculates internal address for Cube-4 architecture.
    """
    i = (x + y + z) % N
    r = y
    s = z
    module_num = i % C
    address = (i // C) + r * (N // C) + s * (N * N // C)
    return module_num, address

def demap_orthogonal_ray(k, y0, z0, n):
    """
    Retrieves the position along a beam parallel to +x axis from bank k.
    """
    return (k - (y0 + z0)) % n
```

### Parameters
*   **$n$**: Resolution dimension [S1][S2, book].
*   **$n'$**: Modulus for arbitrary directions; example value is 517 [S2, book].
*   **$a, b, c$**: Coefficients for arbitrary skewing; example values are 5, 2, 1 [S2, book].
*   **$C$**: Number of memory modules; example value is 4 in Cube-4 [S4, unofficial].
*   **Miniblock Size**: $2 \times 2 \times 2$ voxels [S3, S5, unofficial].

### Edge Cases and Pitfalls
*   **Lateral Shifting:** 3D skewing introduces a lateral shift in voxels between adjacent beams within a slice and between adjacent beams in a row plane perpendicular to a slice [S4, unofficial]. This shifting must be undone during voxel processing, leading to significant communication between adjacent rendering pipelines [S4, unofficial].
*   **Arbitrary Direction Constraints:** The coefficients $a, b, c$ must be carefully selected to avoid collisions for the specific set of viewing directions required [S2, book].
*   **Miniblock Alignment:** The miniblock skewing assumes a $2 \times 2 \times 2$ grouping [S3, S5, unofficial].

## Subtopics

### [Ray Projection via Multiple-Write Bus](4559-ray-projection-via-multiple-write-bus.md)
The Ray Projection via Multiple-Write Bus (VMWB) is a hardware-accelerated mechanism for selecting the front-most non-transparent voxel along a ray in a Cubic Frame Buffer (CFB). It solves the conflict resolution problem inherent in parallel volume rendering by using a dedicated bus to race $n$ processing units against each other, identifying the closest voxel in logarithmic time. Unlike software-based ray casting which iterates through voxels, VMWB performs this selection in parallel across the entire beam, leveraging the skewed memory organization of its parent method to ensure conflict-free data fetch.

### [Block Skewed Memory](22569-block-skewed-memory.md)
Block Skewed Memory is a memory organization scheme for volume rendering that stores data in cubic blocks of $b \times b \times b$ voxels. It optimizes DRAM page-mode bandwidth while maintaining conflict-free ray access. It differs from its parent, [Skewed Memory Organization for Conflict-Free Ray Access](2351-skewed-memory-organization-for-conflict-free-ray-access.md), by applying skew at the block granularity rather than the voxel granularity. This allows all voxels of a block to be stored linearly within a single DRAM page. The approach reduces inter-chip communication overhead compared to voxel-level skewing, at the cost of requiring on-chip reordering buffers.

### Miniblock Memory Layout and Skewing
Miniblock Memory Layout and Skewing is a variant used in VolumePro where voxels are grouped into $2 \times 2 \times 2$ cells called miniblocks [S5, unofficial]. These miniblocks are stored linearly in volume memory and read/written in bursts of eight voxels using SDRAM fast burst mode [S5, unofficial]. The memory module assignment for a miniblock at position $[x, y, z]$ is $k = (\lfloor x/2 \rfloor + \lfloor y/2 \rfloor + \lfloor z/2 \rfloor) \pmod 4$ [S5, unofficial]. This linear skewing guarantees that rendering pipelines always have access to four adjacent miniblocks in any of the three slice orientations [S3, S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Rotating a primitive of $n^3$ voxels is proportional to $n^2 \log n$, where $n^2$ is the number of beams and $\log n$ is the barrel shifting cost, rather than the conventional $n^3$ [S1]. Projection time complexity for arbitrary directions is $O(n \log n)$ [S2, book].
*   **Memory Complexity:** $O(n^3)$ for the volume, distributed across $n$ (or $C$) modules [S1][S4, unofficial].
*   **Performance:** In the CUBE implementation, rotating a room of $n^3$ voxels about a primary axis takes approximately 45 milliseconds using immediate neighbor and 8-skip neighbor links [S1].
*   **Strengths:** Enables simultaneous, conflict-free access to a full ray of voxels in one memory cycle [S2, book]. Supports fast geometric transformations via barrel shifting [S1].
*   **Limitations:** Introduces lateral shifting between adjacent beams, requiring significant communication between adjacent rendering pipelines to undo the shift [S4, unofficial]. The barrel shifter hardware adds complexity [S1].

## Background
The skewed memory organization was developed for the CUBE (Cubic Frame Buffer) architecture and later adapted in systems like VolumePro and Cube-4 [S1][S2, book][S3, S4, unofficial]. The CUBE processor used a barrel shifter to move beams between processing units, leveraging the skewed layout for efficient geometric transformations [S1]. VolumePro utilized miniblock skewing to optimize SDRAM burst access [S3, S5, unofficial]. Cube-4 used 3D skewed memory to allow concurrent fetching of partial beams regardless of viewing direction [S4, unofficial].

## Sources
[S1] The voxblt Engine: A Voxel Frame Buffer Processor, https://doi.org/10.2312/eggh/eggh88/085-102, fetched 2026-10-26
[S2] Viewing and Rendering Processor for a Volume Visualization System, https://doi.org/10.2312/eggh/eggh89/171-178, fetched 2026-10-26 (book)
[S3] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S4] EM-Cube: An Architecture for Low-Cost Real-Time Volume Rendering The Harvard community has made this article openly available..., https://vcg.seas.harvard.edu/publications/19970101-em-cube-an-architecture-for-low-cost-real-time-volume-rendering/paper, fetched 2026-10-29 (unofficial)
[S5] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
