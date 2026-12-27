# Linear Blending Integration

Also called: Integration function, Multi-modality Integration via Linear Blending, Weighted sample integration

## Overview
Linear Blending Integration is a multi-modal rendering technique that combines samples from multiple volume datasets (e.g., CT and MRI) into a single integrated sample value at each ray position before final color and opacity computation [S1]. It differs from pre-processing integration by performing the blend dynamically during the rendering stage, allowing for flexible, intensity-dependent weighting of different anatomical structures without storing redundant volume data [S1].

## How it works
**Inputs:**
* Two volume datasets, $A$ and $B$, sampled at the same virtual ray position [S1].
* Sample values $S_A$ and $S_B$ from datasets $A$ and $B$, respectively [S1].
* An integration factor lookup table mapping intensity values to weights [S1].

**Outputs:**
* A single integrated sample value $S_I$ [S1].

**Data Structures:**
* **Integration Factor Lookup Table:** A table mapping an integer 'Intensity value' to two floating-point values, $\alpha$ and $\beta$ [S1].
    * Structure: `Table[Intensity] -> (alpha: float, beta: float)`
    * Example entries:
        * Intensity 1 -> $\alpha=0.6, \beta=0.7$ [S1]
        * Intensity 2 -> $\alpha=0.2, \beta=0.5$ [S1]

**Steps:**
1. **Sample Acquisition:** Draw sample values $S_A$ and $S_B$ from volume datasets $A$ and $B$ at the same virtual position along the ray [S1].
2. **Factor Determination:** Determine integration factors $\alpha$ and $\beta$ based on the intensity values of the samples by querying the integration factor lookup table [S1].
3. **Weighted Summation:** Compute the final integrated sample value $S_I$ using the linear blending formula:
   $$S_I = \alpha \cdot S_A + \beta \cdot S_B$$
   where $S_A$ is the sample from volume dataset $A$, $S_B$ is the sample from volume dataset $B$, $S_I$ is the final integrated sample value, and $\alpha$ and $\beta$ are the integration factors [S1].
4. **Boundary Check:** Perform a boundary check to ensure $S_I$ does not exceed the permitted maximum value for the output data type or rendering pipeline [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_blending_integration(sample_A, sample_B, intensity, lookup_table, max_value):
    """Integrates two volume modalities using linear blending."""
    # Step 2: Determine integration factors from lookup table
    alpha, beta = lookup_table.get(intensity, (0.5, 0.5))
    # Step 3: Compute final sample
    S_I = alpha * sample_A + beta * sample_B
    # Step 4: Boundary check
    if S_I > max_value:
        S_I = max_value
    return S_I
```

**Parameters:**
* **Integration factors $\alpha$ and $\beta$:** Weights applied to samples from modalities $A$ and $B$, determined by an integration function based on intensity values [S1].
* **Lookup Table:** Maps intensity values to $\alpha$ and $\beta$, with example entries Intensity 1 -> $\alpha=0.6, \beta=0.7$ and Intensity 2 -> $\alpha=0.2, \beta=0.5$ [S1].

**Edge Cases and Pitfalls:**
* **Boundary Overflow:** The integrated sample value $S_I$ may exceed the permitted maximum value, requiring a boundary check (clamping) [S1].
* **Intensity Mapping:** The method relies on a lookup table; if intensity values fall outside the mapped range, the implementation must handle the missing entry, typically by defaulting to neutral weights [G].

## Subtopics

### Multimodal Illumination Model
A sibling technique that also performs illumination model level intermixing [S1]. It differs in how it handles the lighting computation after integration [G]. Choose Linear Blending Integration when memory saving is critical and simple weighted averaging of modalities is sufficient. [Link](16316-multimodal-illumination-model.md)

## Operating characteristics
* **Time Complexity:** Constant time per sample, involving a single lookup and arithmetic operations [G].
* **Memory Complexity:** Low, as the method saves memory compared to pre-processing integration because it does not require storing additional combined volume modalities [S1].
* **Performance:** The LLO-based ray-casting renderer using this method achieved an average 3.8 times speed acceleration compared to conventional ray-casting methods with comparable image quality [S1].
* **Strengths:** Memory efficient; flexible classification of structures from different modalities; simple implementation [S1].
* **Limitations:** Requires careful tuning of the lookup table; potential for value overflow; limited to two modalities in the basic description [S1].

## Background
Linear Blending Integration was introduced in the context of medical simulation and volume rendering, specifically using Linear Level Octree (LLO) for PC-based rendering [S1]. It was developed to allow the visualization of multiple modalities (e.g., CT and MRI) in a single output without the memory overhead of storing combined volumes [S1]. The method is part of a broader approach to multi-pass and compositing techniques in direct volume ray casting [S1].

## Sources
[S1] Shear-Warp Volume Rendering Algorithms Using Linear Level Octree for PC-Based Medical Simulation, https://doi.org/10.1007/3-540-45787-9_76, fetched 2026-10-26
