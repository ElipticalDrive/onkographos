# Shape Deformation for Bandsaw Cutting

Also called: Bandsaw Cutting Deformation

## Overview
A method to deform a triangle mesh to make it more 'cutable' by orthogonal cuts while preserving its overall shape [S1]. It uses rasterized filled silhouettes generated via the mellowmax operator to define a differentiable cut energy, which is minimized against an ARAP regularization term [S1]. It sets itself apart from naive orthogonal cutting by allowing small mesh deformations to remove material that would otherwise obstruct the cut path, thereby reducing the volume difference between the desired cut and the actual result [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A triangle mesh defined by vertices $V$ and face indices $F$ [S1].
*   **Output:** A deformed triangle mesh with updated vertex positions [S1].

**Data Structures**
*   **Voxel Grid ($W$):** A 3D grid of size $n \times n \times n$ containing winding numbers [S1]. Self-intersections result in winding numbers greater than one [S1].
*   **Silhouette Grids ($S_x, S_y, S_z$):** 2D grids of size $n \times n$ representing rasterized filled silhouettes along the x, y, and z axes [S1].
*   **Cut Shape Grid ($S$):** A 3D grid of size $n \times n \times n$ representing the voxelized shape after orthogonal cutting [S1].

**Parameters**
*   **Voxelization Resolution ($n$):** $128$ [S1]. For a $10\text{cm}^3$ wooden block, this yields a resolution of $< 0.8\text{mm}^3$ [S1].
*   **Mellowmax Temperature ($\beta$):** $1000$ [S1].
*   **Regularization Weight ($\alpha$):** $0.05$ [S1].
*   **Optimizer:** Adam [Kingma and Ba 2017] [S1].
*   **Learning Rate:** $10^{-3}$ [S1].

**Steps**
1.  **Voxelization:** Compute the voxelized shape $W \in \mathbb{R}^{n \times n \times n}$ from the input mesh $V, F$ [S1]. The values in $W$ represent winding numbers [S1].
2.  **Silhouette Generation:** Generate rasterized filled silhouettes $S_x, S_y, S_z \in \mathbb{R}^{n \times n}$ using the mellowmax operator [S1]. For the x-direction silhouette:
    $$ (S_x)_{ij} = \frac{1}{\beta} \ln\left(\frac{1}{\beta} \sum_{k} \exp(\beta W_{ijk})\right) $$
    The gradients of the mellowmax operator are computed using the softmax function [S1]. If multiple voxels have the same value, they contribute equally to the gradient [S1]. Similar formulas apply for $S_y$ and $S_z$ by permuting indices appropriately [S1].
3.  **Cut Shape Computation:** Compute the voxelized cut shape $S \in \mathbb{R}^{n \times n \times n}$ as the product of the extruded silhouettes:
    $$ S_{ijk} = (S_x)_{ij} (S_y)_{ik} (S_z)_{jk} $$
    This represents the shape resulting from orthogonal cuts along the three axes [S1].
4.  **Energy Calculation:**
    *   Compute the cut energy $E_{\text{cut}}$, which measures the squared voxelized volume differences between the cut shape and the input voxelized shape:
        $$ E_{\text{cut}} = \sum_{ijk} (S_{ijk} - W_{ijk})^2 $$
        Note that $W$ contains winding numbers $>1$ for self-intersections, which intentionally penalizes self-intersections requiring additional volume [S1].
    *   Compute the ARAP energy $E_{\text{arap}}$ for the deformed mesh [S1].
    *   Compute the total energy:
        $$ E = E_{\text{cut}} + \alpha E_{\text{arap}} $$
5.  **Optimization:** Minimize the total energy $E$ with respect to the vertex positions using gradient descent with the Adam optimizer [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def voxelize_mesh(V, F, n):
    # [G] Computes the winding number grid W of size n x n x n from mesh V, F.
    # Standard differentiable voxelization assigns winding numbers to each voxel.
    W = np.zeros((n, n, n))
    # ... standard winding number computation ...
    return W

def mellowmax(values, beta):
    # Formula from [S1]: 1/beta * ln(1/beta * sum(exp(beta * values)))
    exp_vals = np.exp(beta * values)
    sum_exp = np.sum(exp_vals, axis=-1, keepdims=True)
    return (1.0 / beta) * np.log((1.0 / beta) * sum_exp)

def compute_silhouette(W, axis, beta):
    # W shape: (n, n, n)
    # axis 0 (x): sum over k (dim 2) -> result (n, n) for (i, j)
    # axis 1 (y): sum over j (dim 1) -> result (n, n) for (i, k)
    # axis 2 (z): sum over i (dim 0) -> result (n, n) for (j, k)
    if axis == 0:
        exp_W = np.exp(beta * W)
        sum_exp = np.sum(exp_W, axis=2)
        return (1.0 / beta) * np.log((1.0 / beta) * sum_exp)
    elif axis == 1:
        exp_W = np.exp(beta * W)
        sum_exp = np.sum(exp_W, axis=1)
        return (1.0 / beta) * np.log((1.0 / beta) * sum_exp)
    elif axis == 2:
        exp_W = np.exp(beta * W)
        sum_exp = np.sum(exp_W, axis=0)
        return (1.0 / beta) * np.log((1.0 / beta) * sum_exp)

def compute_arap_energy(V):
    # [G] Computes the As-Rigid-As-Possible energy for mesh V.
    # Standard implementation minimizes local rotation differences.
    return 0.0  # Placeholder for standard ARAP computation

def bandsaw_deformation(V, F, n=128, beta=1000, alpha=0.05, lr=1e-3, iterations=1000):
    V_current = V.copy()
    # [G] Initialize Adam optimizer state for V_current
    m_V = np.zeros_like(V_current)
    v_V = np.zeros_like(V_current)
    t = 0
    for _ in range(iterations):
        W = voxelize_mesh(V_current, F, n)
        S_x = compute_silhouette(W, axis=0, beta=beta)
        S_y = compute_silhouette(W, axis=1, beta=beta)
        S_z = compute_silhouette(W, axis=2, beta=beta)

        # Broadcast to 3D: S_x(i,j), S_y(i,k), S_z(j,k)
        S = S_x[:, :, np.newaxis] * S_y[:, np.newaxis, :] * S_z[np.newaxis, :, :]

        E_cut = np.sum((S - W) ** 2)
        E_arap = compute_arap_energy(V_current)
        E = E_cut + alpha * E_arap

        # [G] Compute gradient dE/dV via chain rule through mellowmax and voxelization
        grad_V = compute_gradient(E, V_current, W, S, S_x, S_y, S_z)
        
        # Adam update
        t += 1
        m_V = 0.9 * m_V + 0.1 * grad_V
        v_V = 0.999 * v_V + 0.001 * grad_V**2
        m_hat = m_V / (1 - 0.9**t)
        v_hat = v_V / (1 - 0.999**t)
        V_current = V_current - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return V_current
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** For a $10\text{cm}^3$ wooden block, the resolution of $n=128$ gives a voxel size of $< 0.8\text{mm}^3$, which is below the precision of many standard bandsaws [S1].
*   **Strengths:** Preserves the overall meaning of the shapes while substantially improving the cut object compared to naive cutting strategies [S1]. The 'cutability' is demonstrated by physically cutting various examples out of wood and polystyrene foam [S1].
*   **Limitations:** The method relies on voxelization, which introduces discretization artifacts. The resolution is limited to $n=128$ in the source [S1].
*   **When to use:** When a mesh needs to be cut by orthogonal bandsaw cuts and the initial shape is not easily cutable without removing significant material or causing self-intersections [S1].
*   **When not to use:** When high-precision cutting is required beyond the voxel resolution, or when the mesh cannot be reasonably approximated by orthogonal cuts [S1].

## Background
The method was introduced in "Differentiable Voxelization of Surface Representations" [S1]. It addresses the problem of directly using silhouettes for sawing, which often leads to shapes that strongly differ from their initial shape due to material that is not removed but does not belong to the input shape [S1]. The idea is to find small deformations of the input that make the shape more cutable but also preserve its overall shape [S1].

## Sources
[S1] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
