# Diffusion Tensor Definition

Also called: DTI Tensor, Diffusion Tensor MRI (DTI) / Stejskal-Tanner PGSE, Diffusion-weighted imaging, PGSE, Pulsed Gradient Spin Echo

## Overview
Diffusion Tensor Definition is the method for estimating the effective diffusion tensor $\mathbf{D}$ from MRI signal measurements by modifying a spin echo sequence to decrease signal amplitude according to water diffusion [S2, unofficial].

## How it works
**Inputs:**
1.  A set of at least six diffusion-weighted images $A(\mathbf{g}_i)$ acquired with distinct gradient directions $\{\mathbf{g}_i\}$ [S2, unofficial].
2.  A non-diffusion-weighted image $A(\mathbf{0})$ (b=0 image) [S2, unofficial].
3.  Sequence parameters: delay $\Delta$, gradient pulse duration $\delta$, and proton gyromagnetic ratio $\gamma$ [S2, unofficial].

**Outputs:**
1.  The 3x3 symmetric diffusion tensor $\mathbf{D}$ at each voxel [S2, unofficial].
2.  Optionally, the baseline signal intensity $A_0$ if cross-terms are considered [S2, unofficial].

**Data Structures:**
*   **Gradient Direction $\mathbf{g}_i$**: A 3D unit vector $(g_x, g_y, g_z)$ [S2, unofficial].
*   **Diffusion Tensor $\mathbf{D}$**: A 3x3 symmetric matrix stored as 6 unique values:
    $$
    \mathbf{D} = \begin{bmatrix} D_{xx} & D_{xy} & D_{xz} \\ D_{xy} & D_{yy} & D_{yz} \\ D_{xz} & D_{yz} & D_{zz} \end{bmatrix}
    $$
*   **Signal $A$**: Scalar float value representing voxel intensity [S2, unofficial].

**Formulas:**
The signal attenuation model is given by the Stejskal-Tanner equation [S2, unofficial]:
$$
A(\mathbf{g}) = A_0 \exp(-b \mathbf{b} : \mathbf{D})
$$
where $\mathbf{b} = \mathbf{g} \otimes \mathbf{g}$ is the b-matrix derived from the gradient direction, and $:$ denotes the double dot product (Frobenius inner product) [S2, unofficial]. The scalar b-value is calculated as [S2, unofficial]:
$$
b = \gamma^2 \delta^2 (\Delta - \delta/3)
$$
If cross-terms between diffusion sensitization and imaging gradients are significant, the measured $A(\mathbf{0})$ differs from the theoretical $A_0$, requiring simultaneous estimation of both [S2, unofficial].

**Gradient Distribution Constraint:**
To ensure unbiased measurement, gradient directions must be evenly distributed over the sphere, satisfying [S2, unofficial]:
$$
\sum_i \mathbf{g}_i \otimes \mathbf{g}_i = \mathbf{I}
$$
where $\mathbf{I}$ is the 3x3 identity matrix [S2, unofficial].

**Eigenvector Properties:**
The diffusion tensor $\mathbf{D}$ yields three orthogonal eigenvectors $\mathbf{v}_{\lambda_1}, \mathbf{v}_{\lambda_2}, \mathbf{v}_{\lambda_3}$ corresponding to eigenvalues $\lambda_1, \lambda_2, \lambda_3$ [S1, unofficial]. They satisfy [S1, unofficial]:
$$
\langle \mathbf{v}_{\lambda_i}, \mathbf{v}_{\lambda_j} \rangle = 0 \quad \text{for } i \neq j
$$
$$
\mathbf{v}_{\lambda_1} \times \mathbf{v}_{\lambda_2} = \mathbf{v}_{\lambda_3}
$$
Eigenvectors are orientationless (direction only, no sign), which can cause interpolation issues if adjacent points have contrary orientations [S1, unofficial].

**Algorithm Steps:**
1.  **Acquisition**: Acquire at least six diffusion-weighted images with gradient directions $\{\mathbf{g}_i\}$ distributed evenly over the sphere [S2, unofficial].
2.  **Preprocessing**: Calculate the b-value $b$ using sequence parameters $\gamma, \delta, \Delta$ [S2, unofficial].
3.  **Linearization**: Take the natural logarithm of the signal equation [S2, unofficial]:
    $$
    \ln\left(\frac{A(\mathbf{g}_i)}{A_0}\right) = -b \mathbf{g}_i^T \mathbf{D} \mathbf{g}_i
    $$
    Note: If cross-terms are ignored, $A_0$ is assumed equal to $A(\mathbf{0})$. If cross-terms are included, $A_0$ is treated as an unknown [S2, unofficial].
4.  **Fitting**: Perform a linear least-squares fit to solve for the elements of $\mathbf{D}$ (and $A_0$ if applicable) [S2, unofficial]. The equation is linear in the unknowns $D_{xx}, D_{yy}, D_{zz}, D_{xy}, D_{xz}, D_{yz}$ (and $A_0$) [S2, unofficial].
    *   *Alternative*: Perform a nonlinear least-squares fit of the original exponential equation [S2, unofficial].
5.  **Symmetry Enforcement**: Ensure the resulting $\mathbf{D}$ is symmetric by setting $D_{ij} = D_{ji}$ [G].
6.  **Positive Definiteness Check**: Verify eigenvalues are non-negative [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def estimate_diffusion_tensor(dw_signals, directions, b_val, A0_image=None, use_cross_terms=False):
    """
    Estimates the diffusion tensor D from diffusion-weighted images using linear least squares.
    
    Args:
        dw_signals: List of 1D arrays (voxel intensities) for each gradient direction.
        directions: List of 3D unit vectors [gx, gy, gz].
        b_val: Scalar b-value calculated from sequence parameters.
        A0_image: 1D array of baseline signal intensities (b=0 image).
        use_cross_terms: Boolean. If True, estimates A0 separately from A(0).
        
    Returns:
        D_tensor: List of 3x3 lists representing the diffusion tensor for each voxel.
        A0_est: Estimated baseline signal intensity (if use_cross_terms is True, else None).
    """
    n_dirs = len(directions)
    if n_dirs < 6:
        raise ValueError("At least 6 gradient directions are required.")

    # Build design matrix X (N_dirs x P)
    P = 6 if not use_cross_terms else 7
    X = []
    for i in range(n_dirs):
        g = directions[i]
        gx, gy, gz = g
        if not use_cross_terms:
            X.append([gx**2, gy**2, gz**2, 2*gx*gy, 2*gx*gz, 2*gy*gz])
        else:
            X.append([1.0, -b_val*gx**2, -b_val*gy**2, -b_val*gz**2, -2*b_val*gx*gy, -2*b_val*gx*gz, -2*b_val*gy*gz])

    # Compute normal equations coefficients (X^T X) once
    XtX = [[sum(X[k][i]*X[k][j] for k in range(n_dirs)) for j in range(P)] for i in range(P)]

    # Process voxels
    n_voxels = len(dw_signals[0])
    D_tensor = []
    A0_est = None

    for v in range(n_voxels):
        Y = []
        if not use_cross_terms:
            a0_val = A0_image[v] if A0_image is not None else dw_signals[0][v]
            for i in range(n_dirs):
                a_i = dw_signals[i][v]
                if a_i <= 0 or a0_val <= 0:
                    Y.append(0.0)
                else:
                    Y.append(-math.log(a_i / a0_val) / b_val)
        else:
            for i in range(n_dirs):
                a_i = dw_signals[i][v]
                Y.append(math.log(max(a_i, 1e-6)))

        # Solve (X^T X) d = X^T Y via Gaussian elimination
        XtY = [sum(X[k][i]*Y[k] for k in range(n_dirs)) for i in range(P)]
        aug = [XtX[i] + [XtY[i]] for i in range(P)]
        for i in range(P):
            pivot = aug[i][i]
            if abs(pivot) < 1e-12:
                d = [0.0] * P
                break
            for j in range(i+1, P):
                factor = aug[j][i] / pivot
                for k in range(i, P+1):
                    aug[j][k] -= factor * aug[i][k]
        else:
            d = [0.0] * P
            for i in range(P-1, -1, -1):
                d[i] = (aug[i][P] - sum(aug[i][j]*d[j] for j in range(i+1, P))) / aug[i][i]

        if not use_cross_terms:
            D = [[0.0]*3 for _ in range(3)]
            D[0][0], D[1][1], D[2][2] = d[0], d[1], d[2]
            D[0][1], D[1][0] = d[3], d[3]
            D[0][2], D[2][0] = d[4], d[4]
            D[1][2], D[2][1] = d[5], d[5]
            D_tensor.append(D)
        else:
            A0_est = math.exp(d[0])
            D = [[0.0]*3 for _ in range(3)]
            D[0][0], D[1][1], D[2][2] = d[1], d[2], d[3]
            D[0][1], D[1][0] = d[4], d[4]
            D[0][2], D[2][0] = d[5], d[5]
            D[1][2], D[2][1] = d[6], d[6]
            D_tensor.append(D)

    return D_tensor, A0_est
```

**Edge Cases and Pitfalls:**
*   **Critical Points**: If two eigenvalues are equal ($\lambda_i = \lambda_j$), the tensor is a critical point [S1, unofficial]. Eigenvectors are not uniquely defined, and anisotropy measures become zero [S1, unofficial].
*   **Cross-terms**: Interactions between diffusion sensitization and imaging gradients make $A(\mathbf{0}) \neq A_0$ [S2, unofficial]. If ignored, bias is introduced. Both $A_0$ and $\mathbf{D}$ must be estimated in this case [S2, unofficial].
*   **Orientation Ambiguity**: Eigenvectors are orientationless [S1, unofficial]. Interpolation across voxels may produce discontinuities if adjacent points have opposite signs for the same eigenvector [S1, unofficial].

## Subtopics

### Tractography
Tractography is the process of obtaining curves of neural pathways by extracting underlying continuous anatomical structures from diffusion tensor data [S3, unofficial]. It uses streamlines, streamtubes, or surfsurfaces to trace paths through the tensor field, aligning the tracing direction with the principal eigenvector field to follow neural fibers [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Not given in the sources.
*   **Limitations**: Not given in the sources.
*   **When to use**: Not given in the sources.
*   **When not to use**: Not given in the sources.

## Background
Diffusion Tensor Imaging (DTI) was developed based on the Pulsed Gradient Spin Echo (PGSE) sequence introduced by Stejskal and Tanner [S2, unofficial]. The method modifies the spin echo sequence to decrease signal amplitude according to water diffusion [S2, unofficial]. The method is used in neuroscience to study brain and central nervous system structure [S2, unofficial] and to obtain curves of neural pathways [S3, unofficial].

## Sources
[S1] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
[S2] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
[S3] PDF Tensor Visualization, http://www.csc.lsu.edu/~karki/courses/SV/19-TensorVis.pdf, fetched 2026-10-28 (unofficial)
