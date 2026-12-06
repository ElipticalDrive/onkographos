# Mesh-adsorbed Gaussian

Also called: MaGS representation

## Overview
Mesh-adsorbed Gaussian (MaGS) is a hybrid scene representation that combines a triangular mesh with 3D Gaussians, where Gaussians are adsorbed to mesh facets rather than being rigidly anchored in 3D space [S1, unofficial]. This allows Gaussians to roam on the surface, increasing their degrees of freedom for movement and deformation [S1, unofficial]. It builds on [Scene Representation and Geometry Constraints](15421-scene-representation-and-geometry-constraints.md) by tying the spatial position of Gaussians to a parametric mesh surface defined by logical coordinates, enabling efficient dynamic reconstruction and simulation [S1, unofficial].

## How it works
**Inputs:** A triangular mesh defined by vertices, facets, and normals, and a set of $N$ 3D Gaussians [S1, unofficial].
**Outputs:** Deformed Gaussian parameters (mean, covariance, opacity, color) for rendering [S1, unofficial].

**Data Structures:**
*   **Mesh:** Vertices $v_i \in \mathbb{R}^3$ for $i=1..N_v$, facets (indices of 3 vertices), and normals $n_j \in \mathbb{R}^3$ for $j=1..M$ [S1, unofficial].
*   **Gaussian $i$:** Logical coordinates $w_i \in [0, 1]^3$, facet index $MeshId$, and standard 3DGS attributes $\boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i, \alpha_i, \mathbf{c}_i$ [S1, unofficial].

**Step 1: Initialization**
Gaussians are randomly initialized with logical coordinates $w_i$ generated randomly, and $MeshId$ evenly distributed across facets to ensure an equal number of Gaussians per facet [S1, unofficial].

**Step 2: Normal Calculation**
Normals at any position on a facet are calculated by linearly interpolating the normals at its three vertices [S1, unofficial].

**Step 3: Mean Position Computation**
For a Gaussian $i$ on facet $j$, the mean position $\boldsymbol{\mu}_i$ is computed using an interpolation function and a Gaussian Hover offset [S1, unofficial].
First, define the interpolation function $f$:
$$ f(w, x, y, z) = w_1 x + w_2 y + (1 - w_1 - w_2)z $$
where $w$ are the logical coordinates and $x, y, z$ are values at the three vertices of the facet [S1, unofficial].
Calculate the scaling factor $l_j$ for facet $j$:
$$ l_j = \frac{|v_{j1}v_{j2}| |v_{j1}v_{j3}|}{|v_{j1}v_{j2} \times v_{j1}v_{j3}|} $$
where $v_{j1}, v_{j2}, v_{j3}$ are the spatial coordinates of the three vertices of facet $j$ [S1, unofficial].
Compute the mean:
$$ \boldsymbol{\mu}_i = f(w_i, v_{j1}, v_{j2}, v_{j3}) + w_{i3} n_j l_j $$
where $n_j$ is the facet normal and $w_{i3}$ is the third component of the logical coordinate vector $w_i$ [S1, unofficial].

**Step 4: Deformation (Dynamic Scenes)**
For dynamic objects, neural networks (MPE-Net, RMD-Net, RGD-Net) are used to predict relative mesh deformation and adjust Gaussian parameters [S1, unofficial]. The relative deformation of facet $j$ is calculated as $\Delta l_j = l'_j / l_j$, where $l_j$ and $l'_j$ are the scaling factors before and after deformation [S1, unofficial].

**Pitfalls:**
*   **Gaussian Hover:** If $w_{i3} \neq 0$, the Gaussian hovers above the mesh surface rather than lying directly on it, which increases the degree of freedom for movement but may introduce artifacts if not handled correctly during optimization [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Origin: Introduced in "Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting" [S1, unofficial]. It addresses the limitations of standard 3DGS in handling dynamic scenes by providing a structured, mesh-based representation that facilitates simulation and deformation [S1, unofficial].

## Sources
[S1] Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting, https://doi.org/10.48550/arXiv.2406.01593, fetched 2026-10-30 (unofficial)
