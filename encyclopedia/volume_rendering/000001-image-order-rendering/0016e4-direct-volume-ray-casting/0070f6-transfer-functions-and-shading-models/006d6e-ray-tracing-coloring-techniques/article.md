# Ray-tracing coloring techniques

Also called: Coloring strategies in ray casting, Scalar vs Color compositing

## Overview
Ray-tracing coloring techniques define two common approaches for combining voxel data during ray tracing to determine final pixel color and intensity [S1]. The first approach combines a scalar value for each voxel encountered by the ray, then renders the resulting combined scalar as greyscale or maps it to a colour for display [S1]. The second approach maps the data to colour before combination, combining full colour information as the ray is being traced [S1].

## How it works
The method consists of two distinct strategies for handling the transfer function and compositing steps defined in [Direct volume ray casting](19-direct-volume-ray-casting.md) [S1].

### Inputs and Outputs
* **Input**: Volumetric dataset $V$, viewing ray, and transfer function $T$ [S1].
* **Output**: Final pixel colour $\mathbf{C}_{\text{out}}$ [S1].

### Data structures
* **Data structures**: Not given in the sources [S1].

### Numbered steps
The ray traversal follows the standard volume rendering pipeline [S1]. The strategies diverge at the compositing stage:
1. **Sampling**: For each sample $i$ along the ray, retrieve the scalar value $V_i$ from the dataset [S1].
2. **Strategy 1 (Scalar Combination)**: Accumulate the scalar values encountered by the ray into a single combined scalar $S_{\text{combined}}$ [S1]. Map $S_{\text{combined}}$ to a colour using a lookup table or transfer function [S1]. Render the mapped colour or greyscale output [S1].
3. **Strategy 2 (Color Combination)**: Map each $V_i$ to a full colour vector $\mathbf{c}_i$ and opacity $\alpha_i$ using the transfer function $T(V_i) \rightarrow (\mathbf{c}_i, \alpha_i)$ [S1]. Combine the full colour information as the ray is traced using the front-to-back compositing equation [S1].

### Formulas
For Strategy 2, the final pixel colour is computed via front-to-back alpha compositing [S1]:
$$ \mathbf{C}_{\text{out}} = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $N$ is the total number of samples along the ray, $\mathbf{c}_i \in [0,1]^3$ is the sample colour, and $\alpha_i \in [0,1]$ is the sample opacity [S1].

### Parameters
* **Transparency**: The transparency of a pixel can vary from being fully opaque to being fully transparent [S1].
* **Typical values**: Typical values for coefficients or exponents are not given in the sources [S1].

### Edge cases
* **Precision and boundary handling**: Precision and boundary handling details are not given in the sources [S1].

## Operating characteristics
* **Strategy 1 (Scalar)**: Not given in the sources [S1].
* **Strategy 2 (Color)**: Not given in the sources [S1].

## Background
These techniques are fundamental to volume visualization, with early implementations appearing in software suites like Karma (Gooch 1996) which utilized texture-based volume rendering [S1]. A number of recent solutions have considered using general purpose 3D visualisation software, including 3D Slicer [S1]. The techniques are applied to visualise spectral cubes, such as data from the HI Nearby Galaxy Survey (THINGS) [S1].

## Sources
[S1] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
