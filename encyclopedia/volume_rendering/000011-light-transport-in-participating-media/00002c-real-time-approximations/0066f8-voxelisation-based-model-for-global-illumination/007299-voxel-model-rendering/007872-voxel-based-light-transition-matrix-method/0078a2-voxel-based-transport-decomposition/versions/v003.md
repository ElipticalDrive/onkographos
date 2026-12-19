# Voxel-Based Transport Decomposition
## Overview
Voxel-Based Transport Decomposition is a technique for pre-resolving and compressing light transport by subdividing the space around prefiltered assets into a voxel grid, splitting the path integral into intra-voxel transport (light inside a single voxel) and inter-voxel transport (light between voxels and non-voxelised scene parts) [S1]. It sets itself apart from sibling methods like the Voxel-based Light Transition Matrix Method by using a generalized angular path space with null-scattering interactions to aggregate intra-voxel transport into a compact throughput function, achieving significantly higher compression (~7 scalars per voxel vs. 256) and faster training times (10–20 minutes vs. 0.5–2 days) [S1].

## How it works
**Inputs:**
*   Scene geometry manifold $\mathcal{M}$ [S1].
*   Predefined voxel grid subdividing the space around prefiltered assets into $m$ disjoint voxels $\mathcal{V}_i$ [S1].
*   Material properties (BRDF $f$, phase function, etc.) for intra-voxel transport [S1].

**Outputs:**
*   Compressed light transport representation stored as approximately 7 scalars per voxel [S1].

**Data Structures:**
*   **Voxel Grid:** A set of $m$ disjoint voxels $\mathcal{V}_i$, each representing a virtual volume with boundary $\partial\mathcal{V}_i$ [S1].
*   **Generalized Manifold $\mathcal{M}'$:** Defined as $(\mathcal{M} \setminus \mathcal{M}_{\bar{\mathcal{V}}}) \cup \bar{\partial\mathcal{V}}$, where $\mathcal{M}_{\bar{\mathcal{V}}} = \bigcup_{i=1}^m (\mathcal{M} \cap \mathcal{V}_i)$ is the union of surfaces inside voxels, and $\bar{\partial\mathcal{V}} = \bigcup_{i=1}^m \partial\mathcal{V}_i$ is the union of all voxel boundaries [S1].
*   **Path Space $\mathcal{X}$:** An angular path parameterization [S1]. A vertex $\mathbf{x}_j \in \mathcal{X}$ is defined by a configuration indicator $\mathbf{c}_j \in \{0, 1\}$ [S1].
    *   If $\mathbf{c}_j = 0$: $\mathbf{x}_j = \omega_j$ (incident light direction only), applying to external geometry $(\mathcal{M} \setminus \mathcal{M}_{\bar{\mathcal{V}}})$ or passing voxels without scattering [S1].
    *   If $\mathbf{c}_j = 1$: $\mathbf{x}_j = (\mathbf{p}'_j, \omega_j)$ (position of pre-scattering incidence $\mathbf{p}'_j \in \partial\mathcal{V}$ and incident direction $\omega_j$), applying to aggregate voxel scattering events [S1].
*   **Path $\bar{\mathbf{x}}$:** A sequence $(\mathbf{x}_0, \dots, \mathbf{x}_{l-1})$ with a corresponding configuration vector $\bar{\mathbf{c}} = (\mathbf{c}_0, \dots, \mathbf{c}_{l-1}) \in \{0, 1\}^l$ [S1].

**Steps:**

1.  **Subdivide Space:** Subdivide the space around prefiltered assets into a grid of $m$ disjoint voxels $\mathcal{V}$ [S1].
2.  **Define Manifold $\mathcal{M}'$:** Construct the manifold that replaces voxelised geometry with the voxel grid:
    $$ \mathcal{M}' = (\mathcal{M} \setminus \mathcal{M}_{\bar{\mathcal{V}}}) \cup \bar{\partial\mathcal{V}} $$
    where $\mathcal{M}$ is the original scene manifold [S1].
3.  **Extend Path Space:** Extend the path space $\mathcal{P}$ to include inter-voxel interactions on voxel boundaries $\partial\mathcal{V}$ by adding null-scattering interactions, modelling inter-volume transitions [S1]. This extension does not alter the value of the path integral [S1].
4.  **Construct Generalized Path Space $\mathcal{X}$:** Define paths on an angular parameterization [S1]. For scattering events, extend vertex $\mathbf{x}_j$ to comprise incident direction $\omega_j$ and pre-scattering incidence position $\mathbf{p}'_j \in \partial\mathcal{V}$ if $\mathbf{c}_j=1$ [S1].
5.  **Recover Vertex Locations:** For a path $\bar{\mathbf{x}}$, recover the physical vertex locations $\mathbf{p}_j$ on manifold $\mathcal{M}'$ by recursive raytracing against $\mathcal{M}'$ in directions $-\omega_j$, starting from preceding points $\mathbf{p}_{j-1}$ and $\mathbf{p}'_{j-1}$ [S1].
6.  **Compute Intra-Voxel Transport $T_{\mathcal{V}}$:** For a voxel, compute the intra-voxel throughput function for paths entering at $(\mathbf{p}_i, \omega_i)$ and exiting at $(\mathbf{p}_o, \omega_o)$:
    $$ T_{\mathcal{V}}(\mathbf{p}_o, \omega_o; \mathbf{p}_i, \omega_i) := \int_{\mathcal{P}_{\mathcal{V}}} T_{\omega_i, \mathbf{p}_i \rightarrow \mathbf{p}_o, \omega_o}(\tilde{\mathbf{v}}) d\mu(\tilde{\mathbf{v}}) $$
    where $\mathcal{P}_{\mathcal{V}} := \bigcup_{n=1}^{\infty} (\mathcal{M} \cap \mathcal{V})^n$ is the space of intra-voxel paths [S1].
7.  **Compute Intra-Voxel Throughput $T_{\omega_i, \mathbf{p}_i \rightarrow \mathbf{p}_o, \omega_o}$:** For an intra-voxel path $\tilde{\mathbf{v}}$ with boundary vertices $\mathbf{v}_0 = \mathbf{p}_o$ and $\mathbf{v}_{n+1} = \mathbf{p}_i$:
    $$ T_{\omega_i, \mathbf{p}_i \rightarrow \mathbf{p}_o, \omega_o}(\tilde{\mathbf{v}}) = f(\omega_o, \mathbf{p}_o, -\omega_o) \prod_{j=1}^{n+1} G(\mathbf{v}_{j-1}, \mathbf{v}_j) f(\omega_{j-1}, \mathbf{v}_j, -\omega_j) $$
    where $G$ is the geometric term and $f$ is the reflectance distribution function [S1].
8.  **Compute Voxel-Based Throughput $T'(\bar{\mathbf{x}})$:** For a path $\bar{\mathbf{x}}$ of length $l$, compute the product over vertices $j=1$ to $l-2$:
    $$ T'(\bar{\mathbf{x}}) = \prod_{j=1}^{l-2} \begin{cases} T_{\mathcal{V}}(\mathbf{p}_j, \omega_{j-1}; \mathbf{p}'_j, -\omega_j) | \omega_j \cdot \mathbf{n}_j | & \text{if } \mathbf{c}_j = 1, \\ f(\omega_{j-1}, \mathbf{p}_j, -\omega_j) | \omega_j \cdot \mathbf{n}_j | V_{\mathcal{M}}(\mathbf{p}_j, \mathbf{p}_{j+1}) & \text{otherwise.} \end{cases} $$
    where $\mathbf{n}_j$ is the normal at $\mathbf{p}_j$, and $V_{\mathcal{M}}$ is point-to-point visibility [S1].
9.  **Compute Path Integral:** Calculate the pixel value $I_j$:
    $$ I_j = \int_{\mathcal{X}} W(\bar{\mathbf{x}}) T'(\bar{\mathbf{x}}) L(\bar{\mathbf{x}}) d\mu'(\bar{\mathbf{x}}) $$
    where $W$ is the path weight and $L$ is the radiance [S1].

**Parameters:**
*   Number of voxels $m$: Not given in the sources [S1].
*   Voxel size: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Null-Scattering:** The method relies on null-scattering interactions to model inter-volume transitions, and the extension must not alter the path integral value [S1].
*   **Vertex Location Recovery:** Vertex locations $\mathbf{p}_j$ must be recovered via recursive raytracing against $\mathcal{M}'$ [S1].
*   **Configuration Indicator:** Correctly distinguishing between $\mathbf{c}_j=0$ (external/passing) and $\mathbf{c}_j=1$ (voxel scattering) is essential for applying the correct throughput term [S1].

## Operating characteristics
*   **Storage:** Stores approximately 7 scalars per voxel on average [S1].
*   **Training Time:** Requires 10–20 minutes on a single consumer GPU [S1].
*   **Comparison:** Compared to Bako et al. [2023] which stores 256 scalars per voxel (~1KB) and requires 0.5–2 days training on 256 V100 GPUs, this approach is significantly more compact and faster to train [S1].
*   **Strengths:** High compression ratio, fast training, clear separation of intra- and inter-voxel transport [S1].
*   **Limitations:** Requires prefiltering assets and voxelization of space around them [S1].

## Background
Voxel-Based Transport Decomposition was introduced in the paper "Neural Prefiltering for Correlation-Aware Levels of Detail" [S1]. It builds on the path integral formulation by Veach [1997] and uses null-scattering interactions typically used for inter-volume transitions [Woodcock 1965] [S1]. It adapts ideas from Jakob [2013] for separating scattering event types [S1].

## Sources
[S1] Neural Prefiltering for Correlation-Aware Levels of Detail, https://zenodo.org/records/8420313, fetched 2026-10-26
