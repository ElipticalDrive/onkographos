# Interblock Interpolation

Also called: Multiresolution Interblock Interpolation

## Overview
Interblock Interpolation is a technique used in GPU-based volume ray casting to handle missing samples between data blocks, allowing for significantly higher data reduction rates [S1, unofficial]. It sets itself apart from standard interpolation methods by operating on block-level boundaries rather than individual voxel neighbors, enabling the reconstruction of continuous fields from sparse, replicated block samples [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of bounded block samples $\phi_b$ from a multiresolution hierarchy [S1, unofficial].
*   **Output:** An interpolated scalar value $\phi$ at a query position [S1, unofficial].

**Data Structures:**
The method relies on a hierarchical block structure where each block is self-contained [S1, unofficial]. The hierarchy typically includes levels such as 1x1, 2x2, 4x4, and 8x8 blocks [S1, unofficial].

**Steps:**
1.  **Identify Missing Samples:** Determine which sample positions within the current rendering block are missing or require interpolation from neighboring blocks [S1, unofficial].
2.  **Replicate Samples:** Replicate samples from neighboring blocks into the missing positions, using either single-sided or double-sided replication to improve continuity [S1, unofficial].
3.  **Compute Interpolated Value:** Calculate the value $\phi$ as a normalized sum of the bounded block samples [S1, unofficial].

**Formula:**
The interpolated value $\phi$ is calculated as:
$$ \phi = \frac{\sum \phi_b}{N} $$
Where $\phi_b$ are the bounded block samples and $N$ is the count of those samples [S1, unofficial].

**Parameters:**
*   **Block Size:** Varies by hierarchy level (1x1, 2x2, 4x4, 8x8) [S1, unofficial].
*   **Data Reduction Ratio:** Achieves 40:1 to 80:1 reduction, corresponding to 1.25% to 2% of the original data size [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Continuity:** Single-sided replication may cause discontinuities at block boundaries, whereas double-sided replication is preferred for improved continuity [S1, unofficial].
*   **Precision:** Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interblock_interpolation(block_samples):
    """
    Computes the interpolated value from bounded block samples.
    
    Args:
        block_samples: List of scalar values representing bounded block samples.
        
    Returns:
        The interpolated scalar value phi.
    """
    # Step 1 & 2: Identify missing samples and replicate from neighbors.
    # The sources do not specify the exact replication logic [S1, unofficial].
    # Step 3: Compute normalized sum
    total = sum(block_samples)
    count = len(block_samples)
    if count == 0:
        return 0.0
    return total / count
```

## Subtopics

### Combining Spans
A technique to limit computation in the distance by stopping interpolation for some rays and using information from neighboring rays instead, drawing spans of $n$ pixels wide [S2, unofficial]. To reduce blockiness, information such as texture coordinates and color can be interpolated across the width of the span if more time or hardware support is available [S2, unofficial]. A pitfall is that voxels become quite blocky in the distance [S2, unofficial]. An alternative approach is discarding every other ray and drawing the frame with interlacing [S2, unofficial].

## Operating characteristics
Data reduction ratios reach 40:1 to 80:1, reducing the data size to 1.25%–2% of the original [S1, unofficial]. In adaptive volume sampling scenarios at 1024x1024 resolution, speed-ups of 2.6–2.8x were observed on ATI X1800 XT and NV GF7800 GTX hardware compared to full density rendering [S1, unofficial]. The primary strength is a significant reduction in memory bandwidth and storage requirements while maintaining visual continuity through interpolation [S1, unofficial]. Limitations include potential blockiness in the distance if spans are not interpolated [S2, unofficial].

## Background
Interblock Interpolation was developed in the context of GPU-based volume ray casting with advanced illumination techniques [S1, unofficial]. It builds on earlier work by Weiler et al. (2000) and Guthe et al. (2002) regarding sample replication and interpolation [S1, unofficial]. The technique is associated with Markus Hadwiger and the VRVIS Research Center in Vienna, Austria [S1, unofficial].

## Sources
[S1] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
[S2] flipcode - Realtime Voxel Landscape Engines, https://www.flipcode.com/archives/Realtime_Voxel_Landscape_Engines-Part_4_Level_of_Detail_and_Optimisation.shtml, fetched 2026-10-30 (unofficial)
