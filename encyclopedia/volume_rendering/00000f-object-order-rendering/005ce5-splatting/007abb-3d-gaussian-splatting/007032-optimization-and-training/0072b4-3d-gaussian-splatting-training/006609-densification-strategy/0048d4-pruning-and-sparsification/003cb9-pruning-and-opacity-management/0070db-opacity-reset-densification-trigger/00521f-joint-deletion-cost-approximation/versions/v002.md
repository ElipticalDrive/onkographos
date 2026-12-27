# Joint Deletion Cost Approximation


## Overview
Joint Deletion Cost Approximation estimates the visual impact of removing multiple 3D Gaussian primitives simultaneously during 3D Gaussian Splatting training [S1, unofficial]. It solves the problem that independent pruning ignores non-linear interactions (reinforcement or cancellation) between nearby Gaussians [S1, unofficial]. It differs from [Smooth Opacity Decay](15326-smooth-opacity-decay.md) by explicitly modeling cross-terms of the rendering error via a quadratic form rather than independent thresholds [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A block of $n_b$ candidate Gaussians with their current covariance matrices, positions, and colors [S1, unofficial].
- **Output:** A quadratic cost function $E_{del}(z_b)$ used to select which Gaussians to delete [S1, unofficial].

**Data Structures:**
- **Response Matrix $R_b$:** An $n_b \times n_b$ symmetric matrix derived from the Jacobian $J_b$ via $R_b = J_b^T J_b$ [S1, unofficial].
- **Deletion Vector $z_b$:** A binary vector of size $n_b$, where $z_{b,i} = 1$ indicates deletion and $z_b = 1 - x_b$ with $x_b$ as retention variables [S1, unofficial].

**Formulas:**
Let $f_b(\xi) \in \mathbb{R}^{m_b}$ stack sampled RGB channels when block-member opacity multipliers are $\xi \in \mathbb{R}^{n_b}$, with all multipliers outside the block fixed at 1 [S1, unofficial]. For a small perturbation $u$ from the identity state ($\xi = 1$):

$$ f_b(1 - u) - f_b(1) = -J_b u + O(\|u\|_2^2) \quad (14) $$

The squared magnitude of the linear term is:

$$ \|J_b u\|_2^2 = u^T R_b u \quad (15) $$

The approximate deletion cost for binary variables $z_b$ is:

$$ E_{del}(z_b) = z_b^T R_b z_b = \sum_i (R_b)_{ii} z_{b,i} + 2 \sum_{i<j} (R_b)_{ij} z_{b,i} z_{b,j} \quad (16) $$

Here, $(R_b)_{ii}$ is the individual squared response, and $(R_b)_{ij}$ measures reinforcement or cancellation between response columns [S1, unofficial].

**Parameters:**
- **$\lambda$:** Count penalty parameter balancing deletion cost against the number of deleted primitives [S1, unofficial].
- **$K$:** Target number of deletions or sparsity constraint [S1, unofficial].

**Steps:**
1. Compute the Jacobian $J_b$ of the rendered image with respect to the opacity multipliers of the candidate block [S1, unofficial].
2. Construct $R_b = J_b^T J_b$ [S1, unofficial].
3. Define binary deletion variables $z_b = 1 - x_b$ [S1, unofficial].
4. Calculate the cost $E_{del}(z_b)$ using Equation (16) [S1, unofficial].
5. Substitute $z_b = 1 - x_b$ and add the count penalty to form the QUBO objective coefficients: $a_i = R_{ii} - 2\sum_{j>i} R_{ij} + \lambda(1-2K)$, $b_{ij} = 2R_{ij} + 2\lambda$, and constant $C = \mathbf{1}^T R \mathbf{1} + \lambda K^2$ [S1, unofficial].
6. Solve the QUBO to select retention variables $x_b$ [S1, unofficial].

**Pitfalls:**
- The approximation assumes a small perturbation $u$ and becomes less accurate when many Gaussians are deleted simultaneously [S1, unofficial].
- To mitigate this, the response matrix $R_b$ is recomputed after model refinement in each subsequent pruning round [S1, unofficial].
- The objective approximates changes from the current rendering rather than error relative to ground truth [S1, unofficial].

## Subtopics

### [3DGS Decimate](24746-3dgs-decimate.md)
A radius-based spatial thinning algorithm that merges Gaussians. Unlike Joint Deletion Cost which selects a subset for deletion, Decimate actively merges primitives. It enforces similarity constraints on color and orientation and avoids unstable covariance decomposition.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources. The source notes that each pair $(i, j)$ is stored in a sparse list of quadratic coefficients [S1, unofficial].
- **Strengths:** Captures interaction effects between nearby Gaussians via off-diagonal terms [S1, unofficial].
- **Limitations:** Approximation error grows with simultaneous deletions; requires frequent recomputation of gradients [S1, unofficial].

## Background
The method originates from the SplatQ paper, which introduces interaction-aware pruning for 3D Gaussian Splatting [S1, unofficial]. It formulates pruning as a Quadratic Unconstrained Binary Optimization (QUBO) problem by expanding the deletion cost into linear and quadratic coefficients [S1, unofficial].

## Sources
[S1] SplatQ: Interaction-Aware Pruning of 3D Gaussian Splatting via Quadratic Selection, https://arxiv.org/abs/2610.13503, fetched 2026-10-29 (unofficial)
