# Fractal Compression

Also called: Barnsley Fern (IFS), Block-based Fractal Compression, IFS Compression, Iterated Function System Compression, Iterative Function Systems, Iterative Function System Compression, 分形压缩

## Overview
Fractal compression is a block-based data reduction method that exploits self-similarity within a volume, storing only the affine transformations required to map a larger "domain" block to a smaller "range" block [S1]. It differs from standard vector quantization by encoding the geometric and photometric relationship between blocks rather than a static codeword reference, allowing for high compression ratios at the cost of extreme computational intensity during encoding [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset $V$.
*   **Output:** A compressed representation consisting of a list of domain block positions and the corresponding affine transformation parameters for each range block [S1].

**Data Structures:**
The compressed data structure stores, for each range block $R$:
1.  The position of the matching larger domain block $D$ within the volume [S1].
2.  The affine transformation parameters mapping $D$ to $R$ [S1]. These transformations handle color and voxel permutations [S1].

**Algorithm Steps:**
1.  **Partitioning:** Divide the volume into non-overlapping range blocks [S1][S3, unofficial].
2.  **Domain Search:** For each range block, search the volume for a larger domain block that is most similar [S1].
3.  **Transformation & Matching:** Apply candidate transformations (permutations, scaling, contrast adjustments) to domain blocks to find near-matches [S1]. If a match is found, store the domain block position and the optimal affine transformation parameters [S1].
4.  **Recursive Subdivision:** If no satisfactory match is found within the current search space, subdivide the range block into smaller sub-blocks and recursively repeat the search for these sub-blocks [S1][S3, unofficial].

**Decompression:**
Decompression is an iterative fixed-point reconstruction process [S1]:
1.  Initialize a reconstruction volume $V_{rec}$ (typically with zeros or the mean value) [G].
2.  Apply the stored affine transformations to map domain blocks to their corresponding range block positions within the reconstruction volume [S1].
3.  Repeat the application iteratively until the volume no longer improves (convergence) or a maximum iteration count is reached [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_volume(volume, range_size, domain_size, max_depth, threshold=0.0):
    """
    Compresses a 3D volume using fractal compression.
    volume: 3D list of voxel values [x][y][z]
    range_size: int, side length of range blocks
    domain_size: int, side length of domain blocks (must be > range_size)
    max_depth: int, maximum recursion depth for subdivision
    threshold: float, maximum allowable error to accept a match
    """
    compressed_data = []
    shape_x, shape_y, shape_z = len(volume), len(volume[0]), len(volume[0][0])

    def get_block(coords, size):
        x, y, z = coords
        return [[[volume[x+dx][y+dy][z+dz] for dz in range(size)] for dy in range(size)] for dx in range(size)]

    def find_best_match(range_coords, current_depth):
        if current_depth >= max_depth:
            return None, None
        best_domain_coords = None
        best_transform = None
        best_error = float('inf')

        for dx in range(0, shape_x - domain_size + 1):
            for dy in range(0, shape_y - domain_size + 1):
                for dz in range(0, shape_z - domain_size + 1):
                    domain_coords = (dx, dy, dz)
                    domain_block = get_block(domain_coords, domain_size)
                    range_block = get_block(range_coords, range_size)
                    error, transform = compute_similarity_and_transform(range_block, domain_block)
                    if error < best_error:
                        best_error = error
                        best_domain_coords = domain_coords
                        best_transform = transform

        if best_error <= threshold:
            return best_domain_coords, best_transform
        else:
            sub_size = range_size // 2
            if sub_size < 1:
                return None, None
            for sx in range(2):
                for sy in range(2):
                    for sz in range(2):
                        sub_coords = (range_coords[0] + sx * sub_size,
                                      range_coords[1] + sy * sub_size,
                                      range_coords[2] + sz * sub_size)
                        sub_domain, sub_transform = find_best_match(sub_coords, current_depth + 1)
                        if sub_domain is not None:
                            compressed_data.append((sub_coords, sub_domain, sub_transform))
            return None, None

    for rx in range(0, shape_x - range_size + 1, range_size):
        for ry in range(0, shape_y - range_size + 1, range_size):
            for rz in range(0, shape_z - range_size + 1, range_size):
                range_coords = (rx, ry, rz)
                domain, transform = find_best_match(range_coords, 0)
                if domain is not None:
                    compressed_data.append((range_coords, domain, transform))
    return compressed_data

def decompress_volume(compressed_data, volume_shape, max_iterations=10):
    """
    Reconstructs volume from fractal compression data.
    """
    reconstruction = [[[0.0 for _ in range(volume_shape[2])] for _ in range(volume_shape[1])] for _ in range(volume_shape[0])]

    for _ in range(max_iterations):
        new_reconstruction = [[[0.0 for _ in range(volume_shape[2])] for _ in range(volume_shape[1])] for _ in range(volume_shape[0])]
        for range_coords, domain_coords, transform in compressed_data:
            domain_block = get_block(reconstruction, domain_coords, transform.domain_size)
            range_block = apply_affine_transform(domain_block, transform)
            for i in range(transform.range_size):
                for j in range(transform.range_size):
                    for k in range(transform.range_size):
                        new_reconstruction[range_coords[0]+i][range_coords[1]+j][range_coords[2]+k] = range_block[i][j][k]
        reconstruction = new_reconstruction
    return reconstruction

def get_block(volume, coords, size):
    x, y, z = coords
    return [[[volume[x+dx][y+dy][z+dz] for dz in range(size)] for dy in range(size)] for dx in range(size)]

def compute_similarity_and_transform(range_block, domain_block):
    domain_resized = downsample(domain_block, len(range_block))
    flat_r = [v for row in range_block for col in row for v in col]
    flat_d = [v for row in domain_resized for col in row for v in col]
    error = sum((r - d) ** 2 for r, d in zip(flat_r, flat_d))
    s = sum(r * d for r, d in zip(flat_r, flat_d)) / max(sum(d**2 for d in flat_d), 1e-8)
    t = (sum(flat_r) - s * sum(flat_d)) / len(flat_r)
    return error, type('Transform', (), {'s': s, 't': t, 'domain_size': len(domain_block), 'range_size': len(range_block)})()

def downsample(block, target_size):
    factor = len(block) // target_size
    return [[[block[i*factor][j*factor][k*factor] for k in range(target_size)] for j in range(target_size)] for i in range(target_size)]

def apply_affine_transform(block, transform):
    return [[[transform.s * v + transform.t for v in col] for col in row] for row in block]
```

**Parameters:**
*   **Block Size:** Not given in the sources [S1].
*   **Domain-to-Range Ratio:** Domain blocks are larger than range blocks. Specific ratios are not given in the sources [S1].
*   **Threshold:** Not given in the sources [S1].
*   **Max Iterations:** Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Computational Intensity:** The search procedure is extremely computationally intensive, making it unsuitable for large volumes or real-time encoding [S1].
*   **Rendering:** Direct rendering from compressed data is problematic due to the iterative reconstruction requirement [S1].
*   **Convergence:** Decompression relies on iterative convergence; insufficient iterations may result in loss of detail [S1].

## Operating characteristics
*   **Time Complexity:** Encoding is extremely high due to the exhaustive block-matching search and potential recursive subdivision [S1]. Decompression is iterative, applying stored transformations until the volume no longer improves [S1].
*   **Memory Complexity:** Compression ratio is high because only transformation parameters and block positions are stored, rather than the full voxel data [S1][S3, unofficial].
*   **Strengths:** High compression ratio; effective for data with self-similar structures [S1][S3, unofficial].
*   **Limitations:** Extremely slow encoding; difficult to render directly from compressed data; not applied to very large volumes [S1].
*   **When to use:** Offline volume compression where storage space is critical and encoding time is not a constraint [S1].
*   **When not to use:** Real-time rendering or large-scale dynamic volumes [S1].

## Background
Fractal compression was proposed by Barnsley and others in the context of Iterated Function Systems (IFS) [S2, unofficial]. In computer graphics, it was adapted for volume data compression by Chidlovskii et al. [CHF96], leveraging the self-similarity of volumetric data [S1]. The method is related to vector quantization but uses affine transformations to map between blocks of different sizes [S1]. While primarily used for offline compression, restricted forms have been proposed for real-time rendering with dictionary methods [S1]. The Barnsley fern, a classic IFS example, demonstrates the power of a few affine transformations to generate complex structures [S2, unofficial].

## Sources
[S1] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] Procedural Graphics: Noise, Fractals and Mathematical Art, https://www.mattcurrent.org/procedural-graphics-guide/, fetched 2026-10-27 (unofficial)
[S3] 体数据压缩技术综述, https://www.jcad.cn/article/id/9d3ce9cd-c97c-4fab-9291-a72fbe7ba37e, fetched 2026-10-30 (unofficial)
