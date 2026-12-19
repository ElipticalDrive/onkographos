# Geometric Anisotropy Metrics (Shape Domain)
Also called: Westin metrics

## Overview
Geometric anisotropy metrics (also known as Westin metrics) are a set of three scalar values ($c_l, c_p, c_s$) derived from the sorted eigenvalues of a symmetric tensor to characterize its geometric shape within a triangular barycentric domain [S1, unofficial][S3, unofficial]. Unlike scalar anisotropy indices that measure the magnitude of deviation from isotropy (e.g., Fractional Anisotropy), these metrics quantify the *type* of anisotropy: linear ($c_l$), planar ($c_p$), or spherical ($c_s$) [S1, unofficial][S3, unofficial]. They are distinct from parent methods like [Shape Attribute](11699-shape-attribute.md) by providing a normalized, orientation-independent parameterization of tensor shape that sums to unity, enabling direct mapping to barycentric visualization techniques [S1, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A symmetric $3 \times 3$ tensor $D$ (e.g., diffusion tensor) at a specific spatial location [S1, unofficial][S2, unofficial].
- Output: Three scalar values $(c_l, c_p, c_s)$ representing linear, planar, and spherical certainty, respectively [S1, unofficial][S3, unofficial].

**Data Structures:**
The input tensor is decomposed into its eigenvalues [S1, unofficial][S2, unofficial]. The output is a tuple or vector of three floats [S1, unofficial][S3, unofficial].

**Steps:**
1. **Eigenvalue Decomposition:** Compute the three eigenvalues $\lambda_1, \lambda_2, \lambda_3$ of the tensor $D$ [S1, unofficial][S2, unofficial][S3, unofficial].
2. **Sorting:** Sort the eigenvalues in descending order: $\lambda_1 \geq \lambda_2 \geq \lambda_3$ [S1, unofficial][S2, unofficial][S3, unofficial].
3. **Trace Calculation:** Compute the trace of the tensor, which is the sum of the eigenvalues: $\text{Tr}(D) = \lambda_1 + \lambda_2 + \lambda_3$ [S2, unofficial][S3, unofficial].
4. **Metric Calculation:** Compute the three metrics using the normalized differences and values of the sorted eigenvalues [S1, unofficial][S2, unofficial][S3, unofficial]:
   - Linear Certainty: $c_l = \frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2 + \lambda_3}$ [S1, unofficial][S2, unofficial]
   - Planar Certainty: $c_p = \frac{2(\lambda_2 - \lambda_3)}{\lambda_1 + \lambda_2 + \lambda_3}$ [S1, unofficial][S2, unofficial]
   - Spherical Certainty: $c_s = \frac{3\lambda_3}{\lambda_1 + \lambda_2 + \lambda_3}$ [S1, unofficial][S2, unofficial]
5. **Validation:** Verify that $c_l + c_p + c_s = 1$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def geometric_anisotropy_metrics(tensor):
    """
    Computes Westin geometric anisotropy metrics (c_l, c_p, c_s) for a 3x3 symmetric tensor.
    
    Args:
        tensor: A 3x3 symmetric matrix (list of lists).
        
    Returns:
        tuple: (c_l, c_p, c_s) floats summing to 1.
    """
    # Step 1: Compute eigenvalues
    eigenvalues = _solve_3x3_symmetric_eigenvalues(tensor)
    
    # Step 2: Sort eigenvalues descending: lambda_1 >= lambda_2 >= lambda_3
    eigenvalues.sort(reverse=True)
    lambda_1 = eigenvalues[0]
    lambda_2 = eigenvalues[1]
    lambda_3 = eigenvalues[2]
    
    # Step 3: Compute trace
    trace = lambda_1 + lambda_2 + lambda_3
    
    # Edge case: If trace is zero, the tensor is zero. 
    # Metrics are undefined. Guard against division by zero [G].
    if trace == 0:
        return (0.0, 0.0, 0.0)
        
    # Step 4: Compute metrics
    c_l = (lambda_1 - lambda_2) / trace
    c_p = 2.0 * (lambda_2 - lambda_3) / trace
    c_s = 3.0 * lambda_3 / trace
    
    return (c_l, c_p, c_s)

def _solve_3x3_symmetric_eigenvalues(matrix):
    """
    Computes eigenvalues of a 3x3 symmetric matrix.
    Returns a list of 3 floats.
    """
    # Standard analytical solver for 3x3 symmetric matrices [G]
    a, b, c = matrix[0][0], matrix[0][1], matrix[0][2]
    d, e = matrix[1][1], matrix[1][2]
    f = matrix[2][2]
    
    # Characteristic polynomial: lambda^3 - p*lambda^2 + q*lambda - r = 0
    p = a + d + f
    q = a*d + a*f + d*f - b*b - c*c - e*e
    r = a*d*f + 2*b*c*e - a*e*e - d*c*c - f*b*b
    
    # Shift to depressed cubic: t^3 + P*t + Q = 0 where lambda = t + p/3
    P = q - p*p/3.0
    Q = 2.0*p*p*p/27.0 - p*q/3.0 + r
    
    # Discriminant
    D = (Q/2.0)**2 + (P/3.0)**3
    
    if D > 0:
        # One real root (should not happen for symmetric matrices)
        u = -Q/2.0 + math.sqrt(D)
        v = -Q/2.0 - math.sqrt(D)
        u = u**(1.0/3.0) if u >= 0 else -((-u)**(1.0/3.0))
        v = v**(1.0/3.0) if v >= 0 else -((-v)**(1.0/3.0))
        t1 = u + v
        t2 = -(u+v)/2.0
        t3 = t2
    else:
        # Three real roots (standard for symmetric matrices)
        rho = math.sqrt(-P/3.0)
        theta = math.acos(Q / (2.0 * rho**3)) if rho > 0 else 0.0
        t1 = 2.0 * rho * math.cos(theta/3.0)
        t2 = 2.0 * rho * math.cos((theta + 2*math.pi)/3.0)
        t3 = 2.0 * rho * math.cos((theta + 4*math.pi)/3.0)
        
    return [t1 + p/3.0, t2 + p/3.0, t3 + p/3.0]
```

**Parameters:**
- $\lambda_i$: Sorted eigenvalues of the diffusion tensor [S1, unofficial][S2, unofficial][S3, unofficial].
- Normalization: The metrics are normalized by the trace ($\lambda_1 + \lambda_2 + \lambda_3$). Alternative normalizations exist (e.g., dividing by $\lambda_1$ or the L2 norm of eigenvalues), but the trace normalization is standard for ensuring the sum is unity [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Isotropic Tensor:** If $\lambda_1 = \lambda_2 = \lambda_3$, then $c_l = 0, c_p = 0, c_s = 1$. The tensor is spherical [G].
- **Linear Tensor:** If $\lambda_2 = \lambda_3 = 0$ (and $\lambda_1 > 0$), then $c_l = 1, c_p = 0, c_s = 0$. The tensor is linear [G].
- **Planar Tensor:** If $\lambda_1 = \lambda_2 > 0$ and $\lambda_3 = 0$, then $c_l = 0, c_p = 1, c_s = 0$. The tensor is planar [G].
- **Numerical Stability:** If the trace is very small (near zero), division by zero or large numerical errors may occur. Guard against this by checking if `trace < epsilon` [G].

## Subtopics

### [Barycentric Mapping for Tensor Shape Exploration](20947-barycentric-mapping-for-tensor-shape-exploration.md)
Barycentric Mapping projects the tensor anisotropy indices ($c_l, c_p, c_s$) onto a 2D hyper-plane (an equilateral triangle) to control opacity and color transfer functions in volume rendering. It distinguishes itself from scalar transfer functions by mapping the geometric shape of diffusion tensors directly to a triangular domain, allowing distinct visual separation of isotropic, linear, and planar diffusion regimes. This method emphasizes important structural features (linear and planar anisotropy) while rendering unimportant regions (isotropic diffusion) transparent.

### Eigenvalue Skewness ($\alpha_3$)
Eigenvalue Skewness is a shape metric that isolates variation between planar (oblate) and linear (prolate) anisotropic tensors [S3, unofficial]. It is orthogonal to FA and RA [S3, unofficial]. It is formulated entirely in terms of the principal invariants and is a prerequisite to finding individual eigenvalues [S3, unofficial]. Pitfalls: Skewness is numerically undefined when variance $\mu_2$ is zero [S3, unofficial]. It is also more sensitive to measurement noise than $\mu_1$ or $\mu_2$ due to involvement of higher powers of differences among eigenvalues [S3, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: $O(1)$ per voxel, dominated by eigenvalue decomposition of a $3 \times 3$ matrix [G].
- Memory: $O(1)$ additional storage per voxel for the three metrics [G].

**Measured Performance:**
- Performance depends on the efficiency of the eigenvalue solver [G].

**Scaling:**
- The metrics are local and independent of neighborhood size, scaling linearly with the number of voxels [G].

**Strengths and Limitations:**
- Strengths: Intuitive geometric interpretation; orientation-independent; sum to unity, facilitating barycentric visualization; distinguishes between linear and planar anisotropy, which FA cannot [S1, unofficial][S3, unofficial].
- Limitations: Requires sorted eigenvalues, which can be computationally more expensive than simple invariants [S3, unofficial].

**When to Use:**
- Use when visualizing tensor fields (e.g., DT-MRI) where distinguishing between fiber-like (linear) and sheet-like (planar) structures is critical [S1, unofficial][S3, unofficial].
- Use when integrating with barycentric mapping techniques [S1, unofficial].

**When Not to Use:**
- Do not use when only the magnitude of anisotropy is needed (use FA or RA instead) [S3, unofficial].

## Background
**Origin:**
The metrics were introduced by Westin et al. in 1997 [S1, unofficial][S3, unofficial]. The paper "Evaluation of Fiber Tracking Algorithms" (cited as [WPG+97] in [S1, unofficial]) proposed these metrics to characterize the shape of diffusion tensors [S3, unofficial].

**History and Development:**
The metrics have been widely adopted in diffusion tensor imaging (DTI) visualization and analysis [S3, unofficial]. They are used in the formulation of superquadric tensor glyphs, tensorlines, and volume rendering [S3, unofficial]. The barycentric shape space defined by these metrics provides an intuitive domain for exploring tensor shapes [S1, unofficial][S3, unofficial].

**Where it is Used:**
- Diffusion Tensor MRI (DT-MRI) visualization [S1, unofficial][S2, unofficial][S3, unofficial].
- Tensor field visualization in scientific computing [S1, unofficial][S2, unofficial].

## Sources
[S1] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
[S2] PDF Tensor Visualization, http://www.csc.lsu.edu/~karki/courses/SV/19-TensorVis.pdf, fetched 2026-10-28 (unofficial)
[S3] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
