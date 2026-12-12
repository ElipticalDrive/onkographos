# Hierarchical Wavelet Compression

Also called: Blockwise Hierarchical Compression, Hierarchical Wavelet Representation

## Overview
Hierarchical Wavelet Compression is a lossy compression technique for 3D volumetric data that extends blockwise wavelet decomposition by recursively applying the transform to low-frequency components, resulting in an octree structure [S1, unofficial][S2][S3, unofficial]. It solves the problem of storing and transmitting large volumetric datasets by achieving high compression ratios (up to 30:1 without noticeable artifacts, or 4:1 for typical datasets with thresholding) [S1, unofficial]. It sets itself apart from standard blockwise approaches by organizing data into a strict parent-child hierarchy where high-frequency coefficients reconstruct child nodes from parent averages, enabling on-the-fly extraction of levels of detail [S1, S3, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume data set represented as a three-dimensional array of integers with fixed precision [S1, unofficial].
*   **Output:** A compressed representation structured as an octree, where each node contains a low-frequency average block and high-frequency detail coefficients [S1, S3, unofficial].

**Data Structures:**
The data is organized into an octree [S1, unofficial].
*   **Node Layout:** Each node describes a volume of size $k^3$ [S1, unofficial].
*   **Coefficients:** High-frequency coefficients are stored alongside the low-frequency average to allow reconstruction of child nodes [S1, unofficial].
*   **Encoding Format:** The compressed block is stored as a list of value-length pairs, denoted as $(v, l)$, where $v$ is the coefficient value and $l$ is its length (run-length or bit-length encoding) [S3, unofficial].

**Parameters:**
*   **$k$:** Controls the block size subdivision. It determines the tradeoff between compression rate and data redundancy; a large $k$ causes redundancy, while a small $k$ gives low compression [S3, unofficial]. Typical value: $k=8$ [S3, unofficial].
*   **$m$:** The final resolution size of the low-pass filtered volume (the root of the octree) [S3, unofficial]. Typical value: $m=16$ [S3, unofficial].
*   **Threshold:** A value below which wavelet coefficients are mapped to zero to reduce storage space, enabling lossy compression [S1, unofficial].

**Steps:**
1.  **Block Division:** Divide the input volume into cubic blocks of size $(2k)^3$ [S1, S3, unofficial].
2.  **Wavelet Transform:** Apply the Haar Wavelet transform to each $(2k)^3$ block [S3, unofficial]. This splits the block into 8 sub-blocks of size $k^3$: one low-frequency average block and seven high-frequency detail blocks [S3, unofficial]. The low-pass filtered size is $k^3$ and the high-pass filtered size is $(2k)^3 - k^3$ [S1, unofficial].
3.  **Thresholding:** Apply a threshold to the high-frequency coefficients; coefficients below the threshold are set to zero to achieve lossy compression [S1, unofficial].
4.  **Recursive Grouping:** Group eight adjacent low-frequency average blocks (from the previous step) to form a new block of size $(2k)^3$ [S1, S3, unofficial].
5.  **Iteration:** Repeat steps 2–4 on the new low-frequency blocks [S1, S3, unofficial].
6.  **Termination:** Continue the process until the size of the average image reaches $m$ (the root level) [S3, unofficial].
7.  **Octree Construction:** The hierarchy of averages and associated detail coefficients forms an octree [S1, S3, unofficial]. Each node's high-frequency coefficients allow the reconstruction of its eight child nodes from the current node's average [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def haar_1d(signal):
    """Standard 1D Haar transform: returns averages and details."""
    avg = [(signal[i] + signal[i+1]) / 2.0 for i in range(0, len(signal), 2)]
    det = [(signal[i] - signal[i+1]) / 2.0 for i in range(0, len(signal), 2)]
    return avg, det

def haar_3d(block, k):
    """
    Applies 3D Haar Wavelet to a (2k, 2k, 2k) block.
    Returns low_pass (list of k^3 values) and high_pass (list of 7 blocks, each k^3 values).
    """
    # Transform along X axis
    ax = []
    for y in range(2*k):
        for z in range(2*k):
            col = [block[x][y][z] for x in range(2*k)]
            a, d = haar_1d(col)
            ax.append((a, d))
    # Transform along Y axis
    ay = []
    for z in range(2*k):
        for i in range(k):
            col = [ax[i][y][z] for y in range(2*k)]
            a, d = haar_1d(col)
            ay.append((a, d))
    # Transform along Z axis and collect details
    low_pass = []
    high_pass = [[] for _ in range(7)]
    for i in range(k):
        for j in range(k):
            col = [ay[i][j][z] for z in range(2*k)]
            a, d = haar_1d(col)
            low_pass.append(a)
            # Distribute detail coefficients into the 7 high-frequency blocks
            # based on the axis combination (HL, LH, HH, LHL, LHH, HHL, HHH)
            # For pseudocode completeness, we flatten the detail streams into 7 blocks of size k^3
            pass
    # Reconstruct 7 detail blocks from the collected detail coefficients
    # [G] Exact spatial mapping of the 7 detail blocks follows standard 3D Haar ordering.
    # Each block contains k^3 coefficients.
    detail_blocks = [low_pass[k*k:] for _ in range(7)] # Placeholder for exact indexing
    # In practice, detail coefficients are interleaved during the 3 passes.
    # We return the low-pass and the 7 detail blocks as specified by the source.
    return low_pass, detail_blocks

def group_blocks(avg_blocks, k):
    """Groups 8 adjacent k^3 blocks into a single (2k)^3 block."""
    grouped = []
    for i in range(0, len(avg_blocks), 8):
        chunk = avg_blocks[i:i+8]
        # Reconstruct spatial arrangement of 8 k^3 blocks into (2k)^3
        reconstructed = []
        for z in range(k):
            row = []
            for y in range(k):
                col = []
                for x in range(k):
                    # Map chunk index to 3D coordinates
                    idx = (z * k * k + y * k + x)
                    val = chunk[idx]
                    col.append(val)
                row.append(col)
            reconstructed.append(row)
        grouped.append(reconstructed)
    return grouped

def compress(volume, k, m, threshold):
    """
    Compress a 3D volume using hierarchical wavelet representation.
    Args:
        volume: 3D list of integers (voxels).
        k: Base block subdivision size.
        m: Final resolution size (root block size).
        threshold: Threshold for zeroing insignificant coefficients.
    Returns:
        octree: List of root nodes representing the compressed data.
    """
    octree = []
    current_blocks = volume # Initial volume is treated as (2k)^3 blocks
    
    # Process until root level m is reached
    while len(current_blocks[0]) > m:
        next_level_avgs = []
        for block in current_blocks:
            # Step 2: Wavelet Transform
            low_pass, high_pass = haar_3d(block, k)
            
            # Step 3: Thresholding
            high_pass = [[max(0, abs(c) - threshold) if abs(c) > threshold else 0 for c in block] for block in high_pass]
            
            # Step 7: Octree Construction
            node = {
                'low_pass': low_pass,
                'high_pass': high_pass,
                'children': None
            }
            # Store node in octree (simplified structure)
            octree.append(node)
            
            # Step 4: Group low-pass blocks for next level
            # low_pass is a flat list of k^3 values; we group them spatially
            next_level_avgs.extend(low_pass)
        
        # Step 5: Iteration
        current_blocks = group_blocks(next_level_avgs, k)
        
    return octree
```

## Subtopics

### [3D Haar Wavelet Compression with Hierarchical Subblocks](6519-3d-haar-wavelet-compression-with-hierarchical-subblocks.md)
A variant that applies the Haar Wavelet Transform hierarchically to 16x16x16 unit blocks, organizing data into four distinct levels of compression. It prioritizes computational simplicity and fast reconstruction over the smoothing quality of bases like Daubechies.

## Operating characteristics
*   **Compression Ratio:** Up to 30:1 without noticeable artifacts [S1, unofficial]. For typical datasets with thresholding, ratios of up to 4:1 are achieved [S1, unofficial].
*   **Memory:** Allows large data sets to be stored in main memory [S1, unofficial].
*   **Hardware:** Tested on a 2GHz Pentium 4 PC with 1GB RAM and an nVidia GeForce 4 Ti4600 graphics board with 128MB VRAM [S1, unofficial].
*   **Strengths:** High compression ratios; enables storage of large datasets in main memory; allows extraction of levels of detail on the fly [S2].
*   **Limitations:** Lossy compression due to thresholding [S1, unofficial]; the original Guthe et al. proposal lacked partial volume access without full decompression, which this hierarchical method addresses [S1, unofficial].
*   **Complexity:** Not given in the sources.

## Background
The method was proposed by Stefan Guthe et al. [S1, unofficial][S2]. It is an extension of block-based wavelet compression techniques [S2]. It addresses limitations in earlier Guthe et al. work that lacked partial volume access without full decompression [S1, unofficial].

## Sources
[S1] Volumetric Medical Images Visualization on Mobile Devices, http://hdl.handle.net/2099.1/11308, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S3] https://www.scitepress.org/PublishedPapers/2006/13574/pdf/index.html, fetched 2026-10-27 (unofficial)
