# Volume Histogram Computation

Also called: Distributed Volume Histogram, Histogram Computation, pe.histogram

## Overview
Volume Histogram Computation is a global operation that calculates the frequency distribution of voxel intensities within a specified volume-of-interest (VOI) across a distributed network [S1, unofficial]. It serves as a foundational statistical tool for subsequent volume processing tasks, such as automatic thresholding, edge detection, and the generation of histogram equalization tables for grey-scale transforms [S1, unofficial]. Unlike local filters that operate on individual voxels or neighborhoods, this method aggregates data from all processing elements (PEs) to provide a complete statistical view of the dataset [S1, unofficial].

## How it works
The method operates in a distributed environment where voxel data is partitioned across multiple processors [S1, unofficial]. The process involves local histogram generation, message passing, and global merging [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Distributed voxel data set; a VOI defined by `transform.sizes`; a `threshold.value` [S1, unofficial].
*   **Output:** A merged 256-bin integer histogram on the host node [S1, unofficial].

**Data Structures and Layouts:**
1.  **Request Message:** Sent from a PE to the network/host [S1, unofficial].
    *   `command`: Identifier for the operation [S1, unofficial].
    *   `pe.histogram`: Command tag [S1, unofficial].
    *   `transform.sizes`: `[3][2]INT` array [S1, unofficial]. Defines the VOI via start- and end-values of voxel indices in X, Y, and Z directions [S1, unofficial].
    *   `threshold.value`: `INT` [S1, unofficial]. Threshold applied during computation [S1, unofficial].
2.  **Response Message:** Sent from the host/merger back to the network or stored on the host [S1, unofficial].
    *   `command`: Identifier [S1, unofficial].
    *   `merge.histogram`: Response tag [S1, unofficial].
    *   `histogram`: `[256]INT` array [S1, unofficial]. The final merged frequency distribution [S1, unofficial].

**Algorithm Steps:**
1.  **Local Computation:** Each PE identifies the voxels belonging to its local partition that fall within the VOI defined by `transform.sizes` [S1, unofficial].
2.  **Thresholding:** The PE applies the `threshold.value` to filter or weight the voxel data during the histogram calculation [S1, unofficial].
3.  **Local Histogram Generation:** The PE computes a frequency distribution (histogram) of the valid voxel intensities [S1, unofficial]. The source specifies a 256-bin integer histogram, implying an 8-bit intensity range (0-255) or a quantized mapping [S1, unofficial].
4.  **Transmission:** Each PE transmits its partial histogram to a host node [S1, unofficial].
5.  **Merging:** The host node receives all partial histograms and sums them element-wise to produce the complete global histogram [S1, unofficial].
6.  **Post-Processing (Optional):** The host may plot the result and generate a histogram equalization table [S1, unofficial]. This table is then transmitted to all nodes for use in automatic thresholding or edge detection [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Distributed Volume Histogram Computation
# Input format: local_voxels is a list of tuples (x, y, z, intensity)
# transform_sizes is a list of lists: [[x_start, x_end], [y_start, y_end], [z_start, z_end]]
# threshold_value is an integer.

def compute_local_histogram(local_voxels, transform_sizes, threshold_value):
    """
    Computes a 256-bin histogram for local voxels within the VOI.
    """
    local_hist = [0] * 256
    x_start, x_end = transform_sizes[0]
    y_start, y_end = transform_sizes[1]
    z_start, z_end = transform_sizes[2]
    
    for x, y, z, intensity in local_voxels:
        if x_start <= x <= x_end and y_start <= y <= y_end and z_start <= z <= z_end:
            # Threshold logic not specified in sources; assuming intensity >= threshold_value [G]
            if intensity >= threshold_value:
                bin_index = max(0, min(255, intensity))
                local_hist[bin_index] += 1
    return local_hist

def merge_histograms(partial_histograms):
    """
    Merges partial histograms from all PEs into a global histogram.
    """
    global_hist = [0] * 256
    for partial_hist in partial_histograms:
        for i in range(256):
            global_hist[i] += partial_hist[i]
    return global_hist

# Main Execution Flow
# 1. Each PE computes its local histogram
local_hist = compute_local_histogram(my_voxels, transform_sizes, threshold_value)

# 2. Send local_hist to Host
# (Standard network transmission of the [256]INT array)

# 3. Host collects all partial histograms and merges them
# (Standard network reception loop over all PEs)
all_partial_hists = receive_from_all_pes()
global_hist = merge_histograms(all_partial_hists)

# 4. Host generates equalization table if needed
# equalization_table = generate_equalization_table(global_hist)
# send_to_all_pes(equalization_table)
```

**Parameters:**
*   `transform.sizes`: `[3][2]INT` array defining the volume-of-interest via start- and end-values of voxel indices in X, Y, Z [S1, unofficial].
*   `threshold.value`: `INT` threshold applied during histogram computation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The histogram uses integer counts [S1, unofficial].
*   **Boundaries:** The VOI is defined by inclusive start/end indices [S1, unofficial].
*   **Thresholding Logic:** The source mentions "applying the threshold" but does not specify if it is a lower bound, upper bound, or range [S1, unofficial].

## Subtopics

### 2D Histogram Generation
Computes a 2D histogram of voxel values across all sub-volumes, applies logarithmic scaling, and normalizes to 8-bit output [S2, unofficial]. It requires `nelts >= 2`; if less, the function returns 0 with an error message [S2, unofficial]. The algorithm allocates a float array `ih[256*256]` initialized to 0 [S2, unofficial]. It iterates over all sub-volumes and voxels, computing a linear index `vox = i*xiSize*yiSize*nelts + j*xiSize*nelts + k*nelts` [S2, unofficial]. It reads values `d[vox]` and `d[vox+1]`, then increments the bin `ih[d[vox] + d[vox+1]*256] += 1` [S2, unofficial]. After counting, it applies a logarithm: `ih[i] = log(ih[i])` [S2, unofficial]. It finds the maximum value `max` and scales to 8-bit: `hist[i] = (unsigned char)(ih[i]/max*255)` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides a global statistical view necessary for adaptive processing like histogram equalization [S1, unofficial].
*   **Limitations:** Limited to 256 bins (8-bit resolution) in the described implementation [S1, unofficial].
*   **When to use:** When global intensity statistics are needed for thresholding, edge detection, or transfer function generation [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The method originates from the TNO report "Voxel Data Processing on a Transputer Network" (DTIC ADA245410), which describes a system for processing voxel data on a distributed transputer network [S1, unofficial]. It is part of a suite of global image processing operations designed to work in conjunction with local filters and grey-scale transforms [S1, unofficial]. The histogram data is used to generate equalization tables, which are then distributed to all nodes for automatic thresholding or edge detection [S1, unofficial].

## Sources
[S1] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
[S2] ouyting/simian-spacemonkey, https://github.com/ouyting/simian-spacemonkey, fetched 2026-10-27 (unofficial)
