# Discrete Wavelet Packet Transform

## Overview
The Discrete Wavelet Packet Transform (DWPT) is a wavelet-based compression method that provides a richer decomposition than the standard Discrete Wavelet Transform (DWT) by recursively decomposing both the detail and approximation coefficients at each level [S1, S2]. It is primarily applied in volume segmentation rather than volume rendering [S1, S2].

## How it works
The DWPT builds on the shared principles of [Wavelet and Pyramid Transforms](3856-wavelet-and-pyramid-transforms.md) [G].

**Inputs and Outputs:**
- Input: A 3D volume data set $V$ of size $N_x \times N_y \times N_z$ [G].
- Output: A set of wavelet packet coefficients organized in a binary tree structure, where each node represents a subband [G].

**Data Structures:**
- **Wavelet Packet Tree:** A binary tree where the root contains the original volume [G]. Each node has two children: a low-pass (approximation) child and a high-pass (detail) child [G].
- **Subband Coefficients:** Each node stores a 3D array of coefficients corresponding to the spatial frequencies filtered by the path from the root [G].

**Steps:**
1. **Initialization:** Start with the root node containing the original volume data $V$ [G].
2. **Decomposition:** For each node in the tree:
   a. Apply a separable 1D filter bank along each axis (x, y, z) [G].
   b. For each axis, convolve with a low-pass filter $h$ and a high-pass filter $g$, followed by downsampling by 2 [G].
   c. This produces approximation and detail subbands [G]. Unlike standard DWT, both the approximation and detail coefficients are candidates for further decomposition [S1, S2].
   d. The node is split into two children: one representing the approximation coefficients and one representing the detail coefficients [G].
3. **Recursion:** Repeat step 2 for each child node until a maximum depth is reached or a stopping criterion is met [G].
4. **Coefficient Storage:** Store the coefficients for each node in the tree [G]. The structure allows for multi-resolution access [G].
5. **Quantization and Entropy Coding:** Quantize the coefficients (lossy) or keep them precise (lossless) [G]. Apply entropy coding (e.g., Huffman, Arithmetic, Run-Length) to the coefficients to produce the compressed bitstream [G].

**Formulas:**
Let $V^{(j)}$ be the volume data at decomposition level $j$ [G]. The approximation coefficients $A^{(j+1)}$ and detail coefficients $D^{(j+1)}$ are computed as:
$$ A^{(j+1)} = \text{Downsample}(V^{(j)} * h) $$
$$ D^{(j+1)} = \text{Downsample}(V^{(j)} * g) $$
where $*$ denotes convolution, $h$ and $g$ are the low-pass and high-pass filters respectively, and $\text{Downsample}$ reduces the spatial dimensions by a factor of 2 [G].

**Parameters:**
- **Decomposition Depth:** The maximum number of levels [G].
- **Filter Type:** The specific wavelet filter used (e.g., Daubechies, Haar) [G].

**Edge Cases and Pitfalls:**
- **Boundary Effects:** Convolution at boundaries requires padding strategies (e.g., symmetric, periodic) [G].
- **Precision:** Quantization error in the wavelet domain may differ from MSE in the spatial domain if the transform is not unitary [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dwpt_decompose(volume, h, g, max_depth):
    # volume: 3D array of shape (Nx, Ny, Nz)
    # h, g: 1D low-pass and high-pass filter arrays
    # max_depth: maximum decomposition levels
    # Returns: root node of the wavelet packet tree

    class Node:
        def __init__(self, data, depth):
            self.data = data
            self.depth = depth
            self.left = None  # approximation child
            self.right = None # detail child

    root = Node(volume, 0)
    queue = [root]

    while queue:
        node = queue.pop(0)
        if node.depth >= max_depth:
            continue
        # Apply separable 1D filter bank along each axis [G]
        approx, detail = _separable_filter(node.data, h, g)
        node.left = Node(approx, node.depth + 1)
        node.right = Node(detail, node.depth + 1)
        queue.append(node.left)
        queue.append(node.right)

    return root

def _separable_filter(data, h, g):
    # Convolve along x, y, z with h and g, then downsample by 2 [G]
    # Sources do not specify the exact implementation.
    def conv_downsample_1d(signal, filt):
        out = [0] * (len(signal) + len(filt) - 1)
        for i, s in enumerate(signal):
            for j, f in enumerate(filt):
                out[i+j] += s * f
        return out[::2]
    
    # Apply 1D filters along each dimension sequentially [G]
    # Standard separable transform applies filters across axes one by one
    approx = [conv_downsample_1d(conv_downsample_1d(conv_downsample_1d(slice, h), h), h) for slice in data]
    detail = [conv_downsample_1d(conv_downsample_1d(conv_downsample_1d(slice, g), g), g) for slice in data]
    return approx, detail
```

## Subtopics

### [3-D Integer Wavelet Packet Transform with Implicit Bit Shifting](8250-3-d-integer-wavelet-packet-transform-with-implicit-bit-shift.md)
This method provides a structure for 3-D integer wavelet transforms that allows coefficients to be scaled using implicit bit shifts to approximate a unitary transformation. It solves the problem where standard integer wavelet transforms are not unitary, causing quantization error in the wavelet domain to differ from the Mean Squared Error (MSE) in the spatial domain, which compromises lossy coding performance. Unlike lifting-based scaling, this approach constrains scaling factors to powers of two, enabling efficient implementation via bit shifts and improving lossless coding efficiency by forcing certain bit planes of large coefficients to zero. It is specifically designed to address the difficulty in 3-D dyadic transforms where scaling factors in the third dimension are not naturally powers of two.

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Measured Performance:** Not given in the sources [G].
- **Strengths:** Offers a richer decomposition than DWT by further decomposing both detail and approximation coefficients [S1, S2].
- **Limitations:** Primarily applied in volume segmentation, not typically in volume rendering [S1, S2].
- **When to Use:** Volume segmentation tasks [S1, S2].
- **When Not to Use:** Standard compressed volume rendering [S1, S2].

## Background
The Discrete Wavelet Transform (DWT) was introduced for compressed volume rendering by Muraki [Mur93], triggering many follow-up works [Wes94, GEA96, GLDH97, LGK97, IP99, Rod99, KS99, NS01, GWGS02, LLYM04, WSKW05, WQ05, She06, KLW*08, WM08] [S1, S2]. The DWPT offers an even richer decomposition by further decomposing both detail and approximation coefficients [S1, S2]. The method has found application in volume segmentation [ASA11] but is not typically applied in volume rendering [S1, S2]. The work of Westermann et al. [Wes94] indicates that the wavelet transform is particularly suited for multiresolution volume visualization [S1, S2]. Guthe et al. [GWGS02] created a block-wise hierarchical decomposition (octree) of volume data followed by an entropy encoding of wavelet coefficients, introducing a priority-based decompression by using block caching and projective classification during rendering [S1, S2]. This approach is currently shared by many compressed rendering systems [S1, S2].

## Sources
[S1] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
