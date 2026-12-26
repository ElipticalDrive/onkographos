# Multiple Scattering Table Representation

Also called: 4D Look-up Table, Radiance table

## Overview
This method stores precomputed double and multiple scattering radiance in a regularly sampled 4D structure to serve as an intermediate representation for neural network-based light transport [S1]. It solves the problem of expensive per-sample neural network queries by allowing fast table lookups and accumulation [S1].

## How it works
**Inputs:**
*   Precomputed neural network model for radiance estimation [S1].

**Outputs:**
*   A 1D GPU buffer containing the 4D radiance table [S1].

**Data Structures:**
The table is a 4D structure indexed by $(z, \rho, \theta, \phi)$, stored as a 1D buffer on the GPU [S1].
*   **Spatial Domain:** $z$ (axial distance) and $\rho$ (radial distance) are sampled per mean-free path (mfp), with a maximum distance of 32 mfp [S1].
*   **Angular Domain:** $\theta$ and $\phi$ are sampled every 10 degrees [S1].
*   **Storage:** The 4D array is flattened into a 1D buffer [S1].

**Steps:**
1.  **Extraction:** Extract precomputed table data from the neural network model for the given material [S1]. This involves computing the double and multiple scattering radiance for each grid point [S1].
2.  **Summation:** Sum the double and multiple scattering tables to form the total scattering radiance table [S1].
3.  **Culling:** For each cell (lobe) in the table, check the precomputed radiance values [S1]. If 90% of the directions in the lobe have low radiance values, discard the lobe to reduce memory and access costs [S1].
4.  **Accumulation (Segment-to-Segment):** To encode camera ray length, accumulate the contribution along the direction $(\theta_i, \phi_i)$ with a length of $5 \times \text{mfp}$ [S1]. This transforms the segment-to-point table into a segment-to-segment table [S1]. This step is accelerated using the GPU [S1].
5.  **Rendering Query:** During rendering, query the table for the current ray's parameters [S1]. Interpolate the multiple scattering radiance from the table and add it to direct illumination and single scattering to obtain the final result [S1].

**Formulas:**
*   **Culling Condition:** Let $L(\theta, \phi)$ be the radiance for a given lobe. If $\frac{\text{count}(\theta, \phi : L(\theta, \phi) < \epsilon)}{\text{total directions}} \ge 0.9$, the lobe is discarded [S1].
*   **Accumulation Length:** $L_{acc} = 5 \times \text{mfp}$ [S1].

**Parameters:**
*   Max spatial distance: 32 mfp [S1].
*   Angular sampling: 10 degrees [S1].
*   Culling threshold: 90% of directions in lobe must have low radiance [S1].
*   Accumulation length: $5 \times \text{mfp}$ [S1].

**Pitfalls:**
*   Training the Segment-to-Segment contribution directly with a neural network tends to overestimate contributions [S1].
*   Precision issues may arise if the 1D buffer indexing is not carefully managed for the 4D structure [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_radiance_table(network_model, mfp):
    # Extract and sum double/multiple scattering tables from network
    table = extract_and_sum_tables(network_model)
    return table

def cull_lobe(radiance_values, threshold=0.9):
    # Discard lobe if 90% of directions have low radiance
    low_count = sum(1 for r in radiance_values if r < epsilon)
    return low_count / len(radiance_values) >= threshold

def accumulate_segment_to_segment(table, theta, phi, length=5.0 * mfp):
    # Accumulate contributions along direction (theta, phi) for given length
    # GPU-accelerated reduction along the ray segment
    return gpu_reduce_along_ray(table, theta, phi, length)
```

## Subtopics

### Segment-to-Segment Table Accumulation
A table representing multiple scattering from a point $(z_i, \rho_i)$ with direction $(\theta_i, \phi_i)$ and length $5 \times \text{mfp}$, created by accumulating contributions along the direction [S1]. It is chosen when the camera ray length needs to be encoded into the scattering approximation [S1]. The accumulation is performed by summing contributions along the direction $(\theta_i, \phi_i)$ with length $5 \times \text{mfp}$ [S1]. A key pitfall is that training this table directly with a neural network tends to overestimate contributions [S1].

## Operating characteristics
*   **Time Complexity:** Query time is $O(1)$ for table lookup, but requires interpolation [S1]. Precomputation extracts table data from the neural network model and performs GPU accumulation [S1].
*   **Memory Complexity:** Proportional to the 4D grid size defined by the spatial sampling (up to 32 mfp in $z$ and $\rho$) and angular sampling (every 10 degrees) [S1]. Culling reduces effective memory usage [S1].
*   **Performance:** Reduces the cost of per-sample neural network computations (3 matrix multiplications and trigonometric evaluations per query) [S1].
*   **Strengths:** Fast rendering queries; reduces expensive neural network calls [S1].
*   **Limitations:** Fixed resolution limits accuracy; culling discards lobes where 90% of directions have low radiance [S1].
*   **When to use:** When real-time performance is critical and material properties are fixed [S1].
*   **When not to use:** When dynamic materials or varying mfp are required without recomputing the table [G].

## Background
Originated in the work on Interactive Simulation of Scattering Effects in Participating Media Using a Neural Network Model [S1]. It builds on Virtual Ray Lights (VRL) [S1]. The method was developed to address the high computational cost of neural network-based light transport simulation by precomputing and storing scattering data in a structured format [S1].

## Sources
[S1] Interactive Simulation of Scattering Effects in Participating Media Using a Neural Network Model, https://doi.org/10.1109/TVCG.2019.2963015, fetched 2026-10-26
