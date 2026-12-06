# Blob Finite Element Method

Also called: Blob representation, Diffusion Approximation for Non-Constant Densities, Finite element scheme with blobs

## Overview
The Blob Finite Element Method is a sparse finite element technique for solving the diffusion equation in participating media with non-constant density distributions [S1, book]. It represents the diffuse intensity field as a superposition of Gaussian blob basis functions, avoiding the high memory and computational costs associated with grid-based finite difference methods [S1, book]. It is distinguished from grid-based solvers by its use of collocation at blob centers and its natural satisfaction of zero-boundary conditions at density edges, making it suitable for interactive graphics where memory is constrained [S1, book].

## How it works
**Inputs:**
- $N$: Number of Gaussian blobs.
- $\{\mathbf{x}_i\}_{i=1}^N$: Centers of the blobs.
- $\{\sigma_i\}_{i=1}^N$: Sizes (standard deviations) of the blobs.
- $\{\rho(\mathbf{x})\}$: Density function of the medium, modeled as a superposition of Gaussian blobs [S1, book].
- $\{\kappa(\mathbf{x})\}$: Diffusion coefficient.
- $\{\alpha(\mathbf{x})\}$: Absorption coefficient.
- $\{S(\mathbf{x})\}$: Source term of the diffusion equation.
- $\sigma_t$: Extinction cross-section.
- $l$: Domain thickness.
- $I_{back}$: Background color.

**Outputs:**
- $\{I_i\}_{i=1}^N$: Diffuse intensity coefficients for each blob.
- $I(x, y)$: Final pixel intensity for a 2D projection.

**Data Structures:**
- **Blob**: A structure containing `center` ($\mathbf{x}_i$, vector), `size` ($\sigma_i$, scalar), `mass` ($m_i$, scalar), and `intensity` ($I_i$, scalar) [S1, book].
- **Density Model**: The density $\rho(\mathbf{x})$ is computed as a superposition of Gaussian blobs [S1, book].

**Steps:**

1. **Initialize Blobs**: Define $N$ blobs with centers $\mathbf{x}_i$, sizes $\sigma_i$, and masses $m_i$ [S1, book]. Ensure that blob centers are not too proximate to avoid numerical instabilities [S1, book].
2. **Define Basis Functions**: For each blob $i$, define the Gaussian kernel:
   $$G(\mathbf{x} - \mathbf{x}_i, \sigma_i) = \exp\left(-\frac{\|\mathbf{x} - \mathbf{x}_i\|^2}{2\sigma_i^2}\right)$$
   [S1, book].
3. **Construct Linear System**: The diffuse intensity is represented as:
   $$I_d^0(\mathbf{x}) = \frac{1}{\rho(\mathbf{x})} \sum_{i=1}^N I_i m_i G(\mathbf{x} - \mathbf{x}_i, \sigma_i)$$
   [S1, book].
   Substitute this representation into the steady-state diffusion equation $\nabla \cdot (\kappa \nabla I_d) - \alpha I_d + S = 0$ and apply the collocation method by setting $\mathbf{x} = \mathbf{x}_j$ for each $j = 1, \dots, N$ [S1, book].
   This yields the system of $N$ equations:
   $$\sum_{i=1}^N m_i I_i \left( \nabla \kappa(\mathbf{x}_j) \nabla G_{ij} - \alpha(\mathbf{x}_j) G_{ij} \right) + S(\mathbf{x}_j) = 0$$
   [S1, book].
   Where:
   $$G_{ij} = \frac{G(\mathbf{x}_j - \mathbf{x}_i, \sigma_i)}{\rho(\mathbf{x}_j)}$$
   [S1, book].
   Note: $\nabla G_{ij}$ is the gradient of the Gaussian kernel with respect to $\mathbf{x}$ evaluated at $\mathbf{x}_j$. Since $G$ depends on $\|\mathbf{x} - \mathbf{x}_i\|$, the gradient is:
   $$\nabla G(\mathbf{x} - \mathbf{x}_i, \sigma_i) = -\frac{\mathbf{x} - \mathbf{x}_i}{\sigma_i^2} G(\mathbf{x} - \mathbf{x}_i, \sigma_i)$$
   [G].
   The term $\nabla \kappa(\mathbf{x}_j)$ is the gradient of the diffusion coefficient at $\mathbf{x}_j$ [G]. If $\kappa$ is constant, this term is zero [G].
4. **Solve Linear System**: Solve the resulting $N \times N$ linear system for the unknown intensities $\{I_i\}$ [S1, book]. LU decomposition is suitable when $N < 200$ [S1, book].
5. **Render**: For a 2D domain with thickness $l$, calculate the final pixel intensity $I(x, y)$ at coordinates $(x, y)$:
   $$I(x, y) = \tau(x, y) I_{back} + (1 - \tau(x, y)) I_{i,j}$$
   [S1, book].
   Where:
   $$\tau(x, y) = \exp(-\sigma_t \rho(x, y) l)$$
   [S1, book].
   $I_{i,j}$ is the diffuse intensity at $(x, y)$, computed by evaluating the basis function expansion:
   $$I_{i,j} = I_d^0(x, y) = \frac{1}{\rho(x, y)} \sum_{i=1}^N I_i m_i G((x, y) - \mathbf{x}_i, \sigma_i)$$
   [S1, book].
   In the source examples, $l=100$ and $I_{back}$ is blue [S1, book].

**Parameters:**
- $l$: Domain thickness, set to 100 in examples [S1, book].
- $I_{back}$: Background color, set to blue in examples [S1, book].
- $N$: Number of blobs; LU decomposition is suitable when $N < 200$ [S1, book].

**Pitfalls:**
- Blob centers must not be too close to each other to avoid numerical instabilities in the linear system [S1, book].
- The method assumes the diffusion approximation is valid [S1, book]. Accuracy has not been rigorously tested against other methods like Discrete Ordinates [S1, book].

## Operating characteristics
- **Time Complexity**: Solving the linear system via LU decomposition is $O(N^3)$ [G]. However, since $N$ is small (e.g., 76), this is very fast [S1, book]. The source reports 0.2 seconds for 76 blobs [S1, book].
- **Memory Complexity**: $O(N)$ for storing blob parameters and the linear system matrix [G]. This is significantly less than grid-based methods which require $O(M)$ where $M$ is the number of grid cells (e.g., $512^2 = 262,144$) [S1, book].
- **Performance**: In a 2D example, the blob method used 76 elements compared to 262,144 for a grid-based method, with computation times of 0.2 seconds vs 30 seconds [S1, book].
- **Strengths**: Low memory usage, fast computation, natural boundary conditions (intensity drops to zero at density edges) [S1, book]. Suitable for interactive graphics [S1, book].
- **Limitations**: Limited to $N < 200$ for efficient LU decomposition. Accuracy of the diffusion approximation itself is not rigorously verified [S1, book].

## Background
The Blob Finite Element Method was proposed as an alternative to memory-intensive grid-based finite difference methods for solving the diffusion equation in participating media with non-constant densities [S1, book]. It was introduced in the context of simulating multiple scattering as a diffusion process [S1, book]. The method builds on the finite element framework and uses Gaussian blobs as basis functions [S1, book]. It is applied to problems such as light beams in constant density atmospheres and non-constant density distributions [S1, book].

## Sources
[S1] Multiple scattering as a diffusion process, https://www.research.autodesk.com/app/uploads/2023/03/multiple-scattering-as-a.pdf_recqmPkBE5ypFr5Dw.pdf, fetched 2026-10-29 (book)
