# Uniform Subsampling Cost Model
Also called: Model 3
## Overview
The Uniform Subsampling Cost Model estimates the total latency for remote visualization tasks where the original volumetric data is subsampled onto a uniform grid, and the reduced grid data is transmitted to a local workstation for isosurface generation [S1]. It differs from its siblings by assuming a fixed grid topology with no additional spatial or coordinate overhead beyond the grid parameters, unlike the Multiresolution Subsampling Cost Model which accounts for variable vertex counts and connectivity in octree structures [S1]. It builds on [Ray-grid traversal](17-ray-grid-traversal.md) by optimizing the parameters under which the rendering strategy runs, rather than altering the traversal logic itself [G].
## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   $N$: Total number of elements in the original dataset [S1].
    *   $I$: Number of isosurfaces to be computed and rendered [S1].
    *   $P$: Number of processors available for parallel computation [S1].
    *   $R$: Network bandwidth in Megabits per second (Mbs) [S1].
    *   $L$: Network latency in seconds (s) [S1].
    *   $C_{Ru}$: Uniform grid subsampling cost (system-dependent computational constant) [S1].
    *   $C_{Iu}$: Uniform grid isosurface cost per element (system-dependent computational constant) [S1].
    *   $N_R$: Number of subsampled elements in the reduced uniform grid [S1].
*   **Outputs:**
    *   $MU$: Total cost (latency) for a single request [S1].

**Data Structures**
The model assumes a uniform grid structure [S1]. The data transmitted consists of grid parameters, scalar data, and error values [S1]. All scalar and integer values are packed as 32-bit fields [S1]. The grid parameters occupy 9 values representing the origin, grid spacing, and problem size in each of the three dimensions [S1]. The scalar data and error occupy 2 values per element [S1].

**Numbered Steps**
1. Compute the first term: computational cost for data reduction on the reduced uniform grid, calculated as $C_{Ru} / P$ [S1].
2. Compute the second term: computational cost for isosurface generation on the reduced uniform grid, calculated as $N_R \cdot C_{Iu} \cdot I$ [S1].
3. Compute the third term: transmission cost for a single request for a subsampled grid, calculated as $\frac{32 \cdot (9 + 2N_R)}{10^6 R}$ [S1].
4. Compute the fourth term: latency cost for a single request, calculated as $2 \cdot L$ [S1].
5. Sum all four terms to obtain the total cost $MU$ [S1].

**Formula**
The total cost $MU$ is defined as [S1]:
$$ MU = \frac{C_{Ru}}{P} + N_R C_{Iu} I + \frac{32 \cdot (9 + 2N_R)}{10^6 R} + 2 L $$

**Symbol Definitions**
*   $C_{Ru}$: Uniform Grid Subsampling Cost [S1].
*   $P$: Number of processors [S1].
*   $N_R$: Number of subsampled elements [S1].
*   $C_{Iu}$: Uniform Grid Isosurface Cost/Element [S1].
*   $I$: Number of isosurfaces [S1].
*   $R$: Network bandwidth in Mbs [S1].
*   $L$: Network latency in seconds [S1].
*   $32$: Bit width of each value [S1].
*   $9$: Number of grid parameter values [S1].
*   $2$: Number of values per element [S1].
*   $10^6$: Conversion factor from bits to Megabits [S1].

**Parameters**
Typical values are not given in the sources [S1]. The parameters $N_R$, $C_{Ru}$, and $C_{Iu}$ are system-dependent and must be measured or estimated for the target hardware and dataset [S1].

**Pseudocode**
The following Python-like pseudocode implements the calculation of the total cost $MU$ [S1].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_uniform_subsampling_cost(
    C_Ru: float,  # Uniform grid subsampling cost [S1]
    P: int,       # Number of processors [S1]
    N_R: int,     # Number of subsampled elements [S1]
    C_Iu: float,  # Uniform grid isosurface cost per element [S1]
    I: int,       # Number of isosurfaces [S1]
    R: float,     # Network bandwidth in Mbs [S1]
    L: float      # Network latency in seconds [S1]
) -> float:
    # Term 1: Computational cost for data reduction on the reduced uniform grid [S1]
    term_reduction = C_Ru / P

    # Term 2: Computational cost for isosurface generation on the reduced uniform grid [S1]
    term_generation = N_R * C_Iu * I

    # Term 3: Transmission cost for a single request [S1]
    # Data transmitted: 9 grid parameters + 2 values (scalar + error) per element [S1]
    # All values are 32-bit [S1]
    total_bits = 32 * (9 + 2 * N_R)
    transmission_cost = total_bits / (10**6 * R)

    # Term 4: Latency cost for a single request [S1]
    latency_cost = 2 * L

    # Total cost [S1]
    MU = term_reduction + term_generation + transmission_cost + latency_cost

    return MU
```

**Edge Cases and Pitfalls**
*   **No Additional Spatial Information:** The model explicitly states that no additional spatial or coordinate information is required beyond the grid structure parameters [S1].
*   **Parallel Assumption:** The model assumes that isosurface computation is performed in parallel across processors [S1].
*   **Fixed Bit Depth:** The model assumes 32-bit information for all scalar and integer values [S1].
*   **Uniform Grid Topology:** The model is only valid for uniform grids [S1].
## Subtopics

### [Multiresolution Subsampling Cost Model](17125-multiresolution-subsampling-cost-model.md)
Estimates latency for octree-based data where variable vertex counts and connectivity overhead are transmitted. Choose this when the data structure is non-uniform and spatial coordinates/connections must be sent.

## Operating characteristics
*   **Time Complexity:** The computational terms depend on the subsampled size $N_R$ and the number of isosurfaces $I$ [S1]. The transmission term is linear with respect to $N_R$ [S1].
*   **Memory Complexity:** The model does not explicitly define memory complexity, but the transmission size is proportional to $N_R$ [S1].
*   **Strengths:** Simple to implement and calculate [S1]. Assumes minimal communication overhead for data reduction due to uniform grid partitioning [S1]. No additional spatial or coordinate information is required [S1].
*   **Limitations:** Does not account for the costs associated with loading and processing the resulting data sets on the local graphics workstation [S1]. Assumes ideal parallelism for isosurface generation [S1]. Not suitable for non-uniform data structures where connectivity overhead is significant [S1].
*   **When to use:** When the data can be effectively subsampled onto a uniform grid and the primary bottleneck is network transmission and basic computational costs for isosurface generation [S1].
*   **When not to use:** When the data structure is non-uniform (e.g., octree) and requires transmission of connectivity information, or when the local workstation's processing capabilities are a significant bottleneck not captured by the model [S1].
## Background
The Uniform Subsampling Cost Model, also known as Model 3, was introduced in the context of comparing remote visualization strategies for interactive exploration of large data sets [S1]. It is part of a family of cost models that include Image-based Rendering (Model 1), Multiresolution Subsampling (Model 4), and others [S1]. The model was developed to provide a quantitative comparison of different remote visualization techniques, specifically focusing on the trade-offs between computational cost, transmission cost, and latency [S1].
## Sources
[S1] Comparison of remote visualization strategies for interactive exploration of large data sets, https://digital.library.unt.edu/ark:/67531/metadc710831/?q=multiresolution volume rendering, fetched 2026-10-28
