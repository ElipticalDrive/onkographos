# Foveated Volume Extraction in Wavelet Domain

Also called: Derive Foveated Volume, ROI Extraction, Wavelet Foveation

## Overview
Foveated Volume Extraction in Wavelet Domain is a method to extract a subset of wavelet coefficients ($W_f$) required to reconstruct a Region of Interest (ROI) at various resolution layers, reducing data size for transmission [S1, unofficial]. It solves the problem of transmitting and rendering high-resolution 3D volume data (such as CT or MRI scans) over networks by focusing computational and bandwidth resources on a user-specified area of interest [S1, unofficial]. Unlike global compression methods that treat all coefficients equally, this method leverages the hierarchical structure of the wavelet transform to identify and prioritize coefficients based on their spatial proximity to a defined "fovea" center [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume $W$ in the wavelet domain (decomposed into approximation and detail coefficients across multiple layers), and an ROI definition specified by a center coordinate $(x, y, z)$ and a region radius $r$ (denoted as $ROI\{(x, y, z), r^3\}$) [S1, unofficial].
*   **Output:** A foveated volume $W_f$, consisting only of the coefficients necessary to reconstruct the ROI at all resolution layers [S1, unofficial].

**Data Structures:**
The volume is decomposed into layers $i = 0, \dots, m_l$ [S1, unofficial].
*   **Layer 0:** The lowest resolution image (average image) [S1, unofficial].
*   **Layer $i$:** Obtained by performing an inverse wavelet transform on layer $i-1$ using the corresponding detailed coefficients from layer $i$ [S1, unofficial].
*   **Layer $m_l$:** The highest resolution layer [S1, unofficial].
*   **Coefficient Layout:** Coefficients are organized in a tree-like structure (e.g., octree for 3D), where each block serves as an atomic unit for transmission [S1, unofficial].

**Parameters:**
*   $N$: Cubic volume size (must be a power of 2) [S1, unofficial].
*   $m$: Size of the average image side (must be a power of 2) [S1, unofficial].
*   $m_l$: Number of layers, calculated as $m_l = \frac{\log_2 N}{m}$ [S1, unofficial].
*   $r$: Region radius of the fovea [S1, unofficial].
*   $s$: ROI size parameter, typically equal to $r$ [S1, unofficial].
*   $\text{minlen}$: Minimum length parameter for boundary constraints (not explicitly defined in sources; typically 1) [S1, unofficial].

**Step-by-Step Method:**

1.  **Define ROI:** Specify the center $(x, y, z)$ and radius $r$ of the fovea in the original high-resolution coordinate space [S1, unofficial].
2.  **Calculate Layer Boundaries:** For each layer $i$ from $0$ to $m_l$, determine the spatial boundaries of the ROI at that resolution [S1, unofficial].
    *   The center of the ROI at layer $i$, denoted $C_i$, is calculated by downscaling the original center:
        $$ C_i = \left( \text{round}\left(\frac{x}{2^{(m_l-i)}}\right), \text{round}\left(\frac{y}{2^{(m_l-i)}}\right), \text{round}\left(\frac{z}{2^{(m_l-i)}}\right) \right) $$
    *   The size of the ROI at layer $i$ is $s^3$ [S1, unofficial].
    *   The boundary coordinates for each axis $t \in \{x, y, z\}$ are:
        $$ \text{begin}_i.t = \text{round}\left(\frac{x}{2^{(m_l-i)}} - \frac{s}{2}\right) $$
        $$ \text{end}_i.t = \text{round}\left(\frac{x}{2^{(m_l-i)}} + \frac{s}{2}\right) - 1 $$
    *   **Boundary Constraint:** The coordinates must satisfy $\text{begin}_i.t, \text{end}_i.t \in [0, \text{minlen} \cdot 2^i - 1]$ [S1, unofficial].
3.  **Identify Coefficients:** For each layer $i$, identify all coefficients (approximation for $i=0$, detail for $i>0$) that are spatially located within the calculated boundaries $[\text{begin}_i, \text{end}_i]$ [S1, unofficial].
4.  **Extract $W_f$:** Collect these identified coefficients to form the foveated volume $W_f$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def extract_foveated_volume(volume_wavelet, center_xyz, radius_r, minlen=1):
    """
    Extracts the foveated volume coefficients from a wavelet-decomposed volume.
    
    Args:
        volume_wavelet: List of layers. layer[0] is approximation, layer[i>0] contains detail coefficients.
                        Each layer is a 3D array indexed as [z][y][x].
        center_xyz: Tuple (x, y, z) of the ROI center in the highest resolution space.
        radius_r: Radius/side-length parameter of the ROI (s).
        minlen: Minimum length parameter for boundary constraints.
        
    Returns:
        foveated_volume: List of layers containing only the ROI coefficients.
    """
    # Determine total number of layers from input structure
    L = len(volume_wavelet)
    m_l = L - 1  # Layer indices run from 0 to m_l
    
    foveated_volume = []
    orig_x, orig_y, orig_z = center_xyz
    s = radius_r
    half_s = s / 2.0
    
    for i in range(L):
        # Calculate scale factor for this layer relative to highest resolution
        scale = 2 ** (m_l - i)
        
        # Calculate boundaries using exact source formulas
        begin_x = math.floor(orig_x / scale - half_s + 0.5)
        end_x = math.floor(orig_x / scale + half_s + 0.5) - 1
        begin_y = math.floor(orig_y / scale - half_s + 0.5)
        end_y = math.floor(orig_y / scale + half_s + 0.5) - 1
        begin_z = math.floor(orig_z / scale - half_s + 0.5)
        end_z = math.floor(orig_z / scale + half_s + 0.5) - 1
        
        # Apply boundary constraints from source
        max_coord = minlen * (2 ** i) - 1
        begin_x = max(0, min(begin_x, max_coord))
        end_x = max(0, min(end_x, max_coord))
        begin_y = max(0, min(begin_y, max_coord))
        end_y = max(0, min(end_y, max_coord))
        begin_z = max(0, min(begin_z, max_coord))
        end_z = max(0, min(end_z, max_coord))
        
        # Extract coefficients within bounds
        layer_data = volume_wavelet[i]
        layer_coeffs = []
        
        # Clamp to actual array dimensions to prevent out-of-bounds access
        dim_z = len(layer_data)
        dim_y = len(layer_data[0]) if dim_z > 0 else 0
        dim_x = len(layer_data[0][0]) if dim_y > 0 else 0
        
        begin_x = max(0, min(begin_x, dim_x - 1))
        end_x = max(0, min(end_x, dim_x - 1))
        begin_y = max(0, min(begin_y, dim_y - 1))
        end_y = max(0, min(end_y, dim_y - 1))
        begin_z = max(0, min(begin_z, dim_z - 1))
        end_z = max(0, min(end_z, dim_z - 1))
        
        # Collect coefficients in the spatial ROI region
        for z in range(begin_z, end_z + 1):
            for y in range(begin_y, end_y + 1):
                for x in range(begin_x, end_x + 1):
                    layer_coeffs.append(layer_data[z][y][x])
                    
        foveated_volume.append(layer_coeffs)
        
    return foveated_volume
```

**Edge Cases and Pitfalls:**
*   **Boundary Clamping:** Coefficients near the volume edges must be clamped to valid indices to avoid out-of-bounds errors [S1, unofficial].
*   **Redundancy in Transmission:** If using block-based transmission, atomic blocks may contain coefficients outside the strict ROI boundary, leading to redundant data transmission [S1, unofficial].
*   **Precision:** Rounding operations in center and boundary calculations must be consistent to ensure the correct coefficients are selected [S1, unofficial].

## Subtopics

### Region-Based Progressive Transmission
A transmission strategy where wavelet foveated volume data is sent progressively from the innermost layer (highest detail/ROI) to outer layers [S1, unofficial]. The priority of a coefficient is inversely proportional to its distance to the center fovea, with the center having the highest priority [S1, unofficial]. It starts by transmitting and rendering the ROI at the highest resolution, then iteratively expands the region layer by layer towards the periphery [S1, unofficial]. Coefficients in each layer are wrapped as atomic packages and sent sequentially from inner to outer layers [S1, unofficial].

### Coarse-to-Fine Progressive Transmission
A transmission strategy that sends data blocks required to construct the ROI iteratively from coarse (low resolution) to fine (high resolution), including parent blocks in the octree [S1, unofficial]. It begins by transmitting the volume at the lowest resolution [S1, unofficial]. Detail coefficients are then transmitted continuously to progressively refine the image based on the distance to the ROI [S1, unofficial]. The algorithm computes the boundary of the ROI at the innermost layer, adds the corresponding data blocks and their parent blocks to a queue, and repeats for outer layers [S1, unofficial]. A pitfall of this method is redundant data transmission: because blocks are atomic units, detail coordinates needed for later steps may be sent in previous steps as part of parent blocks, resulting in more data sent than strictly necessary for reconstruction [S1, unofficial].

## Operating characteristics
*   **Data Reduction:** For an original dataset of size $1024^3$ and a fovea size of $48^3$, the wavelet foveated volume contains approximately $24^3 \times 36 = 497,664$ coefficients, achieving a reduction factor of 2,000 compared to the original size [S1, unofficial].
*   **Transmission Efficiency:** The coarse-to-fine method requires fewer transmission steps (e.g., 2 steps versus 4 in the region-based method for comparable scenarios) but transmits more redundant data due to atomic block constraints [S1, unofficial].
*   **Rendering:** Progressive rendering algorithms are employed to match the transmission order, allowing clients to view and refine the volume iteratively as data arrives [S1, unofficial].

## Background
The method was proposed by Chen C. and Huang in 2006 as part of a system for network-based volume rendering [S1, unofficial]. It addresses the challenges of data transmission and fast volume rendering for large datasets from modern scanners (CT, MRI) accessed by researchers globally [S1, unofficial]. The approach builds on the concept of foveation, where visual attention is focused on a small region, and applies it to the wavelet domain to optimize data transmission and rendering priority [S1, unofficial].

## Sources
[S1] https://www.scitepress.org/PublishedPapers/2006/13574/pdf/index.html, fetched 2026-10-27 (unofficial)
