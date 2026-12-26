# 3D Representation Formulation

Also called: Queryable Model, Unified 3D Representation

## Overview
3D Representation Formulation defines a scene function $F_\Theta$ that maps continuous spatial coordinates (and optionally viewing direction or time) to signal vectors such as density, color, or geometric attributes [S1, G]. It provides a unified mathematical framework that categorizes explicit/discrete structures (e.g., meshes, voxels) and implicit/neural fields (e.g., MLPs, signed distance fields) [S1]. Unlike sibling methods that focus on specific parameterization strategies, this formulation establishes the foundational taxonomy for how 3D data is structured, queried, and differentiated [S1, G].

## How it works
**Inputs and Outputs:**
*   **Input:** Continuous coordinate vector $\mathbf{x} \in \tilde{\mathbf{D}}$ (typically 3D spatial position, potentially augmented with viewing direction $\mathbf{d}$ or time $t$) [G].
*   **Output:** Signal vector containing geometric properties (e.g., 3D coordinates, normals, distances) and appearance attributes (e.g., radiance, color, opacity) [G].

**Data Structures and Layouts:**
The formulation distinguishes two primary structural categories based on the nature of the domain $\tilde{\mathbf{D}}$ and the parameterization $\Theta$:
1.  **Explicit/Discrete Representations:**
    *   **Structure:** Finite sets of coefficients stored in memory [S1].
    *   **Layout:** Polygonal meshes (vertices $\mathbf{V} \in \mathbb{R}^{N_v \times 3}$ and connectivity indices $\mathbf{I} \in \mathbb{Z}^{N_f \times 3}$), point clouds (points $\mathbf{P} \in \mathbb{R}^{N_p \times 3}$ with optional attributes $\mathbf{A} \in \mathbb{R}^{N_p \times k}$), and voxel grids (3D tensor $\mathbf{G} \in \mathbb{R}^{D_x \times D_y \times D_z}$ storing density/occupancy values) [G].
    *   **Access:** Lookup and interpolation (e.g., trilinear interpolation for voxels, barycentric coordinates for meshes) [S1].
2.  **Implicit/Neural Representations:**
    *   **Structure:** Parameterized functions (e.g., Multi-Layer Perceptrons, neural fields) [G].
    *   **Layout:** Network weights $\mathbf{W}$ and biases $\mathbf{b}$ defining $F_\Theta(\mathbf{x})$ [G].
    *   **Access:** Continuous query. The function is evaluated at any point $\mathbf{x}$ to regress properties continuously [S1].

**Numbered Steps for Evaluation:**
1.  **Input Preparation:** Normalize input coordinate $\mathbf{x}$ to the canonical domain (e.g., $[-1, 1]^3$ or unit sphere) [G]. If view-dependent, concatenate viewing direction $\mathbf{d}$ to $\mathbf{x}$ [G].
2.  **Query:** *If Explicit:* Interpolate or look up attributes from the discrete structure using $\mathbf{x}$ [G]. *If Implicit:* Pass $\mathbf{x}$ through the network $F_\Theta$ to output the signal vector [G].
3.  **Differentiation:** Compute gradients $\nabla_\mathbf{x} F_\Theta$ for geometric properties (normals, distances) using automatic differentiation or analytical derivatives [G].
4.  **Rendering Integration:** Sample points along rays and integrate the output signal (e.g., volume rendering integral) to produce 2D images [G].

**Formulas:**
The general mapping for explicit representations is defined as:
$$ f: \tilde{\mathbf{D}} \rightarrow \mathbb{R}^3 \times \mathbf{A} $$
where $\mathbf{s} \in \tilde{\mathbf{D}}$ is the sample point and $\mathbf{p} \in \mathbb{R}^3$ is the resulting 3D coordinate associated with attribute vector $\mathbf{A}$ [S1].

For implicit representations, the function $F_\Theta$ regresses properties continuously:
$$ \mathbf{y} = F_\Theta(\mathbf{x}) $$
where $\mathbf{y}$ contains geometric and appearance properties [S1, G].

**Parameters:**
*   $\Theta$: Network weights or discrete coefficients [S1].
*   $\tilde{\mathbf{D}}$: Input domain dimensionality (3 for static geometry, 4 for dynamic, 5+ for view-dependent) [G].

**Edge Cases and Pitfalls:**
*   **Discrete Irregularity:** Explicit discrete representations (meshes, point clouds) lack a regular, grid-aligned structure, making standard convolution and pooling operations inapplicable [S1].
*   **Permutation Invariance:** Point clouds require permutation-invariant processing because the order of points is arbitrary [S1].
*   **Transformation Sensitivity:** Raw 3D Cartesian coordinates are sensitive to rotation and translation. Networks trained on raw coordinates may fail if the object is transformed, requiring specialized backbones for invariant feature extraction [S1].
*   **Topology Constraints:** Continuous explicit representations are typically limited to objects of fixed topology, usually of low genus [S1].
*   **Memory vs. Resolution:** Discrete implicit representations (voxels) are computationally expensive due to high memory requirements, whereas continuous queryable models (neural fields) address this by providing infinite resolution reconstruction with constant memory usage relative to spatial resolution [S1].

## Subtopics

### [Explicit Surface Representation](18590-explicit-surface-representation.md)
Defines a 3D surface as the graph of a function mapping a 2D domain directly to 3D Euclidean space. It directly outputs coordinates rather than volume occupancy, setting it apart from implicit methods that model density or signed distance. Choose it when modeling surfaces of fixed topology with smooth parameterization is required [G].

### [Trivariate NURBS Representation](24394-trivariate-nurbs-representation.md)
Defines a continuous volume using tensor-product Non-Uniform Rational B-Splines. It provides an analytical, resolution-independent definition of geometry and attributes, setting it apart from neural fields that rely on learned weights. Choose it when exact evaluation at any point within a parametric domain is required [G].

## Operating characteristics
*   **Memory Complexity:** Explicit/Discrete scales with the number of primitives (vertices, voxels) [G]. Implicit/Neural has a constant memory footprint with respect to spatial resolution, depending only on network size or grid resolution [S1, G].
*   **Time Complexity:** Explicit/Discrete offers fast lookup and interpolation [S1]. Implicit/Neural has slower per-point evaluation due to network inference but allows infinite resolution without increasing storage cost [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Explicit/Discrete scales linearly with geometric complexity. Implicit/Neural scales with network depth/width and query frequency, independent of output image resolution [G].
*   **Strengths:** Unifies diverse representation types under a single mathematical framework [S1]. Implicit/Neural methods support arbitrary topologies and infinite resolution [S1]. Explicit/Discrete methods are native to 3D sensors (LiDAR, RGB-D) and efficient for rendering [S1].
*   **Limitations:** Discrete methods struggle with standard neural network operations (convolution/pooling) due to irregular structure [S1]. Implicit methods require careful handling of unbounded scenes [S1].
*   **When to Use:** Use Explicit/Discrete for sensor data integration, real-time rendering with fixed resolution, or simple geometries [G]. Use Implicit/Neural for high-fidelity reconstruction, arbitrary topology handling, and resolution-independent storage [G].

## Background
The formulation categorizes and compares explicit/discrete structures and implicit/neural fields to establish a unified mathematical framework [S1]. The distinction between explicit and implicit representations is fundamental: explicit methods store coefficients accessed via lookup, while implicit methods parameterize a function to regress properties continuously [S1]. This formulation also addresses the limitations of discrete implicit representations (high memory) by introducing continuous queryable models (neural fields) [S1]. It is used to bridge the gap between traditional computer graphics representations and modern learning-based approaches by providing a common taxonomy for scene representation [S1].

## Sources
[S1] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
