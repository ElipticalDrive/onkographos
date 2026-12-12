# Mixed-Primitive Densification


## Overview
Mixed-Primitive Densification extends 3D Gaussian Splatting by introducing Gaussian triangles and lines alongside standard ellipsoids to better represent thin, linear, or planar structures [S1, unofficial].

## How it works
**Inputs and Outputs:** Not given in the sources. [G]

**Data Structures:**
*   **Gaussian Ellipsoid:** Standard 3D Gaussian Splatting representation [S1, unofficial].
*   **Gaussian Triangle:** Defined by three vertices, each with a position $\mu_i$ ($i=1,2,3$), sharing a common opacity $\alpha$ and spherical harmonics coefficients [S1, unofficial].
*   **Gaussian Line:** Defined by two endpoints, each with a position $\mu_i$ ($i=1,2$), sharing a common opacity $\alpha$ and spherical harmonics coefficients [S1, unofficial].

**Parameters:**
*   $\omega_{\text{dist}}$: Maximum pairwise L2 distance threshold for vertex clustering. Set to $0.5$ [S1, unofficial].
*   $\omega_{\text{pear}}$: Threshold for collinearity detection based on the absolute Pearson correlation coefficient. Set to $0.9$ [S1, unofficial].
*   $\eta_{\text{max}}$: Factor by which a Gaussian's extent exceeds the local wavelength along a principal direction, derived from the multi-scale structure tensor [S2].
*   Densification frequency: Applied every $500$ iterations [S2].

**Steps:**
1.  **Primitive Selection:** Identify planar or linear structures by checking if the maximum pairwise L2 distance between vertices is below $\omega_{\text{dist}}$ and the absolute Pearson correlation coefficient exceeds $\omega_{\text{pear}}$ [S1, unofficial].
2.  **Mixed-Primitive Densification (Cloning/Splitting):** When a Gaussian triangle or line is cloned or split into two new primitives:
    *   For triangles: Assign $\mu_1$ to each new triangle following the standard Gaussian Splatting rule for splitting ellipsoids [S1, unofficial]. Assign $\mu_2$ and $\mu_3$ to both new triangles identically to the original parent triangle's $\mu_2$ and $\mu_3$ [S1, unofficial].
    *   For lines: Assign $\mu_1$ to each new line following the standard splitting rule [S1, unofficial]. Assign $\mu_2$ to both new lines identically to the original parent line's $\mu_2$ [S1, unofficial].
3.  **Structure-Aware Densification:** Determine the split factor $n$ directly from the eigenvalue ratio $\eta$ to adapt to anisotropic structures [S2]. Compute $n = \lceil \sqrt{\eta} \rceil$ independently for each dimension to avoid excessive splitting when $\eta$ is large or noisy [S2]. Generate $n_x \times n_y \times n_z$ children on a regular grid in the unit cube [S2]. Additionally, apply AbsGS densification every $100$ iterations to populate empty regions so structure-aware densification can leverage existing primitives [S2].
4.  **Child Initialization:** For each child primitive, compute position $\boldsymbol{\mu}_{\text{child}}^{(i,j,k)} = \boldsymbol{\mu}_{\text{parent}} + \boldsymbol{R}_{\text{parent}} \cdot (\mathbf{s}_{\text{parent}} \odot \mathbf{g}^{(i,j,k)})$ and scaling $\mathbf{s}_{\text{child}} = \mathbf{s}_{\text{parent}} \oslash (n_x, n_y, n_z)$, where $\mathbf{g}$ are grid coordinates and $\odot$, $\oslash$ denote element-wise multiplication and division [S2].
5.  **Optimization:** Optimize positions, opacities, and attributes of the new primitives using gradient descent on the rendering loss [S1, unofficial]. An additional $\ell_2$ loss is applied for faster convergence [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clone_primitive(primitive):
    """Creates a shallow copy of a primitive object."""
    new_prim = type(primitive)()
    new_prim.type = primitive.type
    new_prim.mu_1 = primitive.mu_1
    new_prim.mu_2 = primitive.mu_2
    new_prim.mu_3 = primitive.mu_3 if hasattr(primitive, 'mu_3') else None
    new_prim.opacity = primitive.opacity
    new_prim.scale = primitive.scale
    return new_prim

def densify_mixed_primitive(primitive):
    """
    Densifies a mixed primitive (Triangle or Line) by cloning and offsetting vertices.
    Standard Gaussian Splatting splits ellipsoids by offsetting the center along the largest covariance axis.
    We apply the same offset logic to the first vertex $\mu_1$ of the new primitives [G].
    """
    # Standard GS split offset: shift by a fraction of the scale along the first axis
    offset = primitive.scale[0] * 0.5
    new_mu_1 = primitive.mu_1 + offset

    if primitive.type == 'triangle':
        new_tri_1 = clone_primitive(primitive)
        new_tri_2 = clone_primitive(primitive)
        new_tri_1.mu_1 = new_mu_1
        new_tri_1.mu_2 = primitive.mu_2
        new_tri_1.mu_3 = primitive.mu_3
        new_tri_2.mu_1 = new_mu_1
        new_tri_2.mu_2 = primitive.mu_2
        new_tri_2.mu_3 = primitive.mu_3
        return [new_tri_1, new_tri_2]
    elif primitive.type == 'line':
        new_line_1 = clone_primitive(primitive)
        new_line_2 = clone_primitive(primitive)
        new_line_1.mu_1 = new_mu_1
        new_line_1.mu_2 = primitive.mu_2
        new_line_2.mu_1 = new_mu_1
        new_line_2.mu_2 = primitive.mu_2
        return [new_line_1, new_line_2]
```

## Subtopics

### Structure-aware Densification
A densification strategy that determines the split factor directly from the structure tensor eigenvalue ratio $\eta_{\text{max}}$, allowing Gaussians to adapt their shape for anisotropic structures and reach fine resolution in fewer iterations than uniform shrinkage methods [S2]. Unlike previous methods that split each Gaussian into two children with uniform shrinkage requiring multiple iterations, this method determines split factors from local frequency content, reaching necessary resolution in fewer cycles [S2]. It is applied every 500 iterations [S2].

**Formula:**
The number of children $n$ along a specific axis is calculated as:
$$ n = \lceil \sqrt{\eta} \rceil $$
where $\eta$ is the eigenvalue ratio for that axis [S2].

The position of each child Gaussian is calculated as:
$$ \boldsymbol{\mu}_{\text{child}}^{(i,j,k)} = \boldsymbol{\mu}_{\text{parent}} + \boldsymbol{R}_{\text{parent}} \cdot (\mathbf{s}_{\text{parent}} \odot \mathbf{g}^{(i,j,k)}) $$
where $\boldsymbol{\mu}$ is position, $\boldsymbol{R}$ is rotation matrix, $\mathbf{s}$ is scaling vector, $\odot$ is element-wise multiplication, and $\mathbf{g}$ are grid coordinates in the unit cube [S2].

The children's scaling vectors are defined as:
$$ \mathbf{s}_{\text{child}} = \mathbf{s}_{\text{parent}} \oslash (n_x, n_y, n_z) $$
where $\oslash$ denotes element-wise division [S2].

**Parameters:**
*   $\eta_{\text{max}}$: The factor by which the Gaussian's extent exceeds the local wavelength along the $i$-th principal direction, derived from the multi-scale structure tensor [S2].
*   Densification frequency: Every 500 iterations [S2].

**Comparison:**
This method avoids excessive splitting when $\eta$ is large or noisy by using a concave mapping ($\sqrt{\eta}$) instead of a linear one [S2]. It computes $\eta$ independently for each dimension [S2].

## Operating characteristics
*   **Complexity:** Not given in the sources. [G]
*   **Performance:** The method allows reaching the necessary resolution in fewer densification cycles compared to uniform shrinkage methods [S2].
*   **Strengths:** Not given in the sources. [G]
*   **Limitations:** Not given in the sources. [G]

## Background
Mixed-Primitive Densification was introduced in "A Mixed-Primitive-based Gaussian Splatting Method for Surface Reconstruction" [S1, unofficial]. Structure-aware Densification was introduced in "Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification" [S2].

## Sources
[S1] A Mixed-Primitive-based Gaussian Splatting Method for Surface Reconstruction, https://core.ac.uk/works/308836756, fetched 2026-10-30 (unofficial)
[S2] Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification, https://doi.org/10.1145/3799902.3811212, fetched 2026-10-30
