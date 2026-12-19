# FCC Lattice Sampling

Also called: FCC dataset lattice, FCC lattice, Face Centered Cubic (FCC) Lattice, Face-centered cartesian lattice

## Overview
FCC Lattice Sampling is a 3D sampling method that defines a lattice as a subset of the Cartesian lattice, offering superior sampling efficiency and optimality for signals sampled at a depressed rate [S1]. It differs from its sibling BCC Grid Sampling [13572-bcc-grid-sampling.md] by being optimal for depressed-rate signals, whereas BCC is optimal for band-limited and isotropic signals [S1]. It provides the densest packings of equal-sized spheres among regular lattices, making it space-efficient for storage [S2, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D signal or volume data intended for sampling [S1].
*   **Output:** A set of sample points defined by the FCC lattice structure, or volume data stored on this lattice [S1].

**Data Structures:**
Points can be stored as integer coordinates $(x, y, z)$ satisfying the parity constraint, or mapped via a generator matrix [S1].

**Formulas and Definitions:**
1.  **General 3D Lattice:** A lattice $L$ is determined by all integer linear combinations of a non-singular generator matrix $G$:
    $$ L = \{ G \cdot \mathbf{v} : \mathbf{v} \in \mathbb{Z}^3, G \in \mathbb{R}^{3 \times 3}, \det(G) \neq 0 \} \quad \text{(Eq 1)} $$ [S1]
2.  **FCC Generator Matrix:** The specific generator matrix $G$ for the FCC lattice is:
    $$ G = \begin{bmatrix} 0 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{bmatrix} \quad \text{(Eq 3)} $$ [S1]
3.  **FCC Lattice Definition (Subset):** The FCC lattice $L_{FCC}$ is defined as a subset of the Cartesian lattice $\mathbb{Z}^3$ where the sum of coordinates is even:
    $$ L_{FCC} = \{ (x, y, z) \in \mathbb{Z}^3 : x + y + z \text{ is even} \} \quad \text{(Eq 4)} $$ [S1]

**Parameters:**
*   **Generator Matrix $G$:** Must be non-singular ($\det(G) \neq 0$) [S1].
*   **Signal Spectrum:** The FCC lattice is applicable if the frequency spectrum of the signal represented in the volume is spherical [S2, book].

**Steps to Generate/Use FCC Lattice:**
1.  Determine the bounding box or domain of the volume data [G].
2.  Iterate through integer coordinates $(x, y, z)$ within the domain [G].
3.  Check the parity condition: if $(x + y + z) \pmod 2 == 0$, the point is part of the FCC lattice [S1].
4.  Alternatively, generate points using the generator matrix $G$ by iterating over integer vectors $\mathbf{v} \in \mathbb{Z}^3$ and computing $G \cdot \mathbf{v}$ [S1].
5.  Store or sample the volume data at these valid lattice points [G].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** When iterating over a rectangular bounding box, points near the edges may be excluded if they do not satisfy the parity constraint, potentially creating irregular boundaries [G]. Ensure boundary handling accounts for the sparse nature of the lattice compared to Cartesian grids [G].
*   **Signal Mismatch:** FCC is optimal for signals sampled at a depressed rate, whereas BCC is optimal for band-limited and isotropic signals [S1].

## Subtopics

### [Normalized Free-Space Water Field](20524-normalized-free-space-water-field.md)
The Normalized Free-Space Water Field is a volumetric representation for underwater rendering that models light attenuation and backscatter using fixed Gaussian bases on an FCC lattice. It differs from standard 3D Gaussian Splatting by decoupling the spatial sampling lattice from the optical parameter optimization, ensuring that the integral of the optical mass remains consistent under lattice refinement. It solves the problem of simulating participating media by optimizing only two non-negative RGB density vectors per lattice point (direct and backscatter attenuation) while keeping geometry fixed to prevent transport mass changes via geometric resizing.

### FCC Lattice Storage
A storage variant that organizes volume data directly on the FCC lattice points to minimize memory footprint while preserving spatial relationships [S2, book].

## Operating characteristics
*   **Efficiency:** More efficient than Cartesian lattice for sampling [S1].
*   **Optimality:** Optimal for signals sampled at a depressed rate [S1].
*   **Storage:** Provides the densest packings of equal-sized spheres among regular lattices, offering space-efficient storage [S2, book].
*   **Usage:** Suitable for medical and scientific datasets, GPU ray casting, and mobile volume rendering [S1].
*   **Limitations:** Not optimal for band-limited and isotropic signals, where BCC is preferred [S1].

## Background
The FCC lattice was introduced as a method to improve sampling efficiency over Cartesian lattices [S1]. It is recognized as one of the most optimal regular lattices for space-efficient storage [S2, book]. The dual of the FCC lattice in the spatial domain is the Body-Centered Cartesian (BCC) lattice [S2, book].

## Sources
[S1] Real-Time Volume Rendering of FCC Datasets Using Box-Splines on the Mobile Platforms, https://hal.science/hal-05467237v1, fetched 2026-10-27
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
