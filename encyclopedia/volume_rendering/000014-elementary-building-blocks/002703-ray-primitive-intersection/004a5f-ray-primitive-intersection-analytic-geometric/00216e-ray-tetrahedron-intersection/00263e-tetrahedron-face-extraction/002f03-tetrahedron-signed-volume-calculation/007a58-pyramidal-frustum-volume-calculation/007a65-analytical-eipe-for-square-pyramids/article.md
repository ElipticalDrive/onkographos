# Analytical EIPE for Square Pyramids

Also called: Alternative EIPE for Square Pyramids, Analytical EIPE for Frustums, Square Pyramid EIPE

## Overview
This method provides a computationally efficient, closed-form formulation for the Exact Integral Positional Encoding (EIPE) specifically for square pyramidal frustums, avoiding the need to decompose the volume into multiple triangular faces as required by general polyhedral methods [S1]. It solves the problem of integrating positional encoding functions over a frustum defined by a known camera pose and pixel width, offering a direct alternative to the face-based summation approach used in [Pyramidal Frustum Volume Calculation](24429-pyramidal-frustum-volume-calculation.md) [S1].

## How it works
**Inputs:**
*   $t_i, t_{i+1}$: The near and far distances of the frustum along the ray [S1].
*   $\omega$: The pixel width (angular size) of the square pyramid base [S1].
*   $\mathbf{R}$: The $3 \times 3$ rotation matrix of the camera pose, with elements $r_{ij}$ [S1].
*   $\mathbf{o}$: The origin of the camera pose, with first element $o_1$ [S1].
*   $l$: The positional encoding frequency level [S1].

**Outputs:**
*   $V$: The volume of the square pyramidal frustum [S1].
*   $I_x$: The numerator integral for the x-coordinate (used to compute the mean position $\mu_x = I_x / V$) [S1].

**Data Structures:**
No complex data structures are required. The method relies on scalar arithmetic and vector dot products [S1]. The vectors $\boldsymbol{\eta}_j$ are constant for a given $\omega$ [S1].

**Steps:**

1.  **Calculate Volume ($V$):**
    The volume is derived by integrating the cross-sectional area over the ray depth [S1]. The cross-section is a square with side length proportional to the depth $z'$ [S1].
    $$V = \frac{\omega^2}{3} (t_{i+1}^3 - t_i^3) \quad (45)$$

2.  **Define Local Coordinate Vectors ($\boldsymbol{\eta}_j$):**
    Define four vectors corresponding to the corners of the square pyramid's base in local coordinates $(x', y', z')$, where $x', y' \in [-\omega/2, \omega/2]$ and $z' \in [t_i, t_{i+1}]$ [S1]. The vectors $\boldsymbol{\eta}_j$ represent the coefficients of $x', y', z'$ in the linear transformation to world coordinates [S1]:
    $$\boldsymbol{\eta}_1 = \begin{bmatrix} \frac{\omega}{2} \\ \frac{\omega}{2} \\ 1 \end{bmatrix}, \quad \boldsymbol{\eta}_2 = \begin{bmatrix} -\frac{\omega}{2} \\ \frac{\omega}{2} \\ 1 \end{bmatrix}, \quad \boldsymbol{\eta}_3 = \begin{bmatrix} \frac{\omega}{2} \\ -\frac{\omega}{2} \\ 1 \end{bmatrix}, \quad \boldsymbol{\eta}_4 = \begin{bmatrix} -\frac{\omega}{2} \\ -\frac{\omega}{2} \\ 1 \end{bmatrix} \quad (52)$$

3.  **Compute $\zeta_j$ for each corner:**
    For each $j \in \{1, 2, 3, 4\}$, compute $\zeta_j$ as the dot product of $\boldsymbol{\eta}_j$ and the first row of the rotation matrix $\mathbf{R}$ [S1]:
    $$\zeta_j = \boldsymbol{\eta}_j^\top \begin{bmatrix} r_{11} \\ r_{12} \\ r_{13} \end{bmatrix} \quad (51)$$
    Note: $\zeta_j$ represents the contribution of the local coordinates to the world x-coordinate for the $j$-th corner [S1].

4.  **Compute $C_j$ for each corner:**
    For each $j \in \{1, 2, 3, 4\}$, compute $C_j$ using the limits $t_i$ and $t_{i+1}$ [S1]:
    $$C_j = \cos(2^l (t_{i+1}\zeta_j + o_1)) - \cos(2^l (t_i\zeta_j + o_1)) \quad (50)$$

5.  **Compute Numerator Integral ($I_x$):**
    The integral $I_x = \iiint \sin(2^l x) dx' dy' dz'$ is solved analytically [S1]. The solution is:
    $$I_x = \frac{1}{2^{3l} r_{11} r_{12}} \left[ \frac{C_1}{\zeta_1} - \frac{C_2}{\zeta_2} - \frac{C_3}{\zeta_3} + \frac{C_4}{\zeta_4} \right] \quad (49)$$
    *Note: The signs in the bracket correspond to the corners: $(+, -, -, +)$ for indices 1, 2, 3, 4 respectively [S1].*

6.  **Handle Indeterminate Cases:**
    If $r_{11} = 0$ and $r_{12} = 0$, the denominator in Eq. (49) becomes zero [S1]. In this case, substitute $r_{11}=0$ and $r_{12}=0$ directly into the integral definition (Eq. 48) before integration, or apply L'Hopital's rule [S1]. The world x-coordinate simplifies to $x = r_{13}z' + o_1$ [S1]. The integral becomes:
    $$I_x = \int_{t_i}^{t_{i+1}} \int_{-\omega/2}^{\omega/2} \int_{-\omega/2}^{\omega/2} \sin(2^l (r_{13}z' + o_1)) dx' dy' dz'$$
    $$I_x = \omega^2 \int_{t_i}^{t_{i+1}} \sin(2^l (r_{13}z' + o_1)) dz'$$
    $$I_x = \omega^2 \left[ -\frac{\cos(2^l (r_{13}z' + o_1))}{2^l r_{13}} \right]_{t_i}^{t_{i+1}} = \frac{\omega^2}{2^l r_{13}} \left( \cos(2^l (r_{13}t_i + o_1)) - \cos(2^l (r_{13}t_{i+1} + o_1)) \right)$$
    [G] If $r_{13}$ is also 0, then $x = o_1$ is constant, and $I_x = V \sin(2^l o_1)$.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def analytical_eipe_square_pyramid(t_i, t_i_plus_1, omega, R, o, l):
    """
    Computes Volume V and x-numerator integral I_x for a square pyramidal frustum.
    
    Args:
        t_i: Near distance of the frustum.
        t_i_plus_1: Far distance of the frustum.
        omega: Pixel width of the square pyramid base.
        R: 3x3 rotation matrix (list of lists or similar), R[i][j] is r_ij.
        o: Camera origin vector, o[0] is o_1.
        l: Positional encoding frequency level.
        
    Returns:
        V: Volume of the frustum.
        I_x: Numerator integral for x-coordinate.
    """
    r11 = R[0][0]
    r12 = R[0][1]
    r13 = R[0][2]
    o1 = o[0]
    
    # Step 1: Calculate Volume
    # V = (omega^2 / 3) * (t_{i+1}^3 - t_i^3)
    V = (omega ** 2 / 3.0) * (t_i_plus_1 ** 3 - t_i ** 3)
    
    # Check for indeterminate case where r11 and r12 are both zero
    # [G] Use a small epsilon for floating-point comparison
    if abs(r11) < 1e-9 and abs(r12) < 1e-9:
        # Handle degenerate case: x depends only on z'
        # I_x = (omega^2 / (2^l * r13)) * (cos(2^l * (r13 * t_i + o1)) - cos(2^l * (r13 * t_i_plus_1 + o1)))
        if abs(r13) < 1e-9:
            # [G] x is constant o1
            I_x = V * math.sin(2 ** l * o1)
        else:
            term1 = math.cos(2 ** l * (r13 * t_i + o1))
            term2 = math.cos(2 ** l * (r13 * t_i_plus_1 + o1))
            I_x = (omega ** 2 / (2 ** l * r13)) * (term1 - term2)
        return V, I_x

    # Step 2: Define eta vectors
    # eta1 = [w/2, w/2, 1]
    # eta2 = [-w/2, w/2, 1]
    # eta3 = [w/2, -w/2, 1]
    # eta4 = [-w/2, -w/2, 1]
    
    w_half = omega / 2.0
    
    # Step 3: Compute zeta_j for each corner
    # zeta_j = eta_j dot [r11, r12, r13]
    # zeta1 = w/2 * r11 + w/2 * r12 + 1 * r13
    zeta1 = w_half * r11 + w_half * r12 + r13
    # zeta2 = -w/2 * r11 + w/2 * r12 + 1 * r13
    zeta2 = -w_half * r11 + w_half * r12 + r13
    # zeta3 = w/2 * r11 - w/2 * r12 + 1 * r13
    zeta3 = w_half * r11 - w_half * r12 + r13
    # zeta4 = -w/2 * r11 - w/2 * r12 + 1 * r13
    zeta4 = -w_half * r11 - w_half * r12 + r13
    
    # Step 4: Compute C_j for each corner
    # C_j = cos(2^l * (t_{i+1} * zeta_j + o1)) - cos(2^l * (t_i * zeta_j + o1))
    
    arg1_1 = 2 ** l * (t_i_plus_1 * zeta1 + o1)
    arg2_1 = 2 ** l * (t_i * zeta1 + o1)
    C1 = math.cos(arg1_1) - math.cos(arg2_1)
    
    arg1_2 = 2 ** l * (t_i_plus_1 * zeta2 + o1)
    arg2_2 = 2 ** l * (t_i * zeta2 + o1)
    C2 = math.cos(arg1_2) - math.cos(arg2_2)
    
    arg1_3 = 2 ** l * (t_i_plus_1 * zeta3 + o1)
    arg2_3 = 2 ** l * (t_i * zeta3 + o1)
    C3 = math.cos(arg1_3) - math.cos(arg2_3)
    
    arg1_4 = 2 ** l * (t_i_plus_1 * zeta4 + o1)
    arg2_4 = 2 ** l * (t_i * zeta4 + o1)
    C4 = math.cos(arg1_4) - math.cos(arg2_4)
    
    # Step 5: Compute I_x
    # I_x = (1 / (2^(3l) * r11 * r12)) * [ C1/zeta1 - C2/zeta2 - C3/zeta3 + C4/zeta4 ]
    
    # Handle potential division by zero for zeta_j if necessary, though typically non-zero for valid frustums
    # If any zeta_j is 0, the term C_j/zeta_j should be handled via limit (L'Hopital), 
    # but for general implementation, we assume non-degenerate geometry for the main path.
    
    term1 = C1 / zeta1
    term2 = C2 / zeta2
    term3 = C3 / zeta3
    term4 = C4 / zeta4
    
    bracket_sum = term1 - term2 - term3 + term4
    
    denominator = (2 ** (3 * l)) * r11 * r12
    
    I_x = bracket_sum / denominator
    
    return V, I_x
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ per frustum [S1]. The method involves a fixed number of arithmetic operations and trigonometric evaluations, independent of the number of faces [S1].
*   **Memory Complexity:** $O(1)$. No additional storage is required beyond the input parameters [S1].
*   **Strengths:** Significantly faster than general polyhedral EIPE methods because it avoids decomposing the pyramid into triangles and summing integrals over each face [S1]. It is specifically optimized for the square pyramid shape common in NeRF frustums [S1].
*   **Limitations:** Only applicable to square pyramids. It requires the camera pose and pixel width to be known and constant for the frustum [S1]. It fails (requires special handling) when the camera's x-axis is perpendicular to the frustum's axis of symmetry in a specific way ($r_{11}=0, r_{12}=0$) [S1].
*   **When to use:** When rendering with square pyramidal frustums and computational efficiency is critical, and the camera pose is available [S1].
*   **When not to use:** For non-square pyramids or general polyhedra. Use [Pyramidal Frustum Volume Calculation](24429-pyramidal-frustum-volume-calculation.md) or general ray-primitive intersection methods instead [S1].

## Background
This method was introduced in **Exact-NeRF** [S1] as an alternative to the general EIPE formulation. The general EIPE can be applied to any shape with known vertices, but the computational cost increases with the number of triangular faces [S1]. By focusing on the specific geometry of a square pyramid (which is the shape of the frustum in mip-NeRF and similar methods), a more efficient closed-form solution was derived [S1]. The formulation leverages the known camera pose $[\mathbf{R}|\mathbf{o}]$ and pixel width $\omega$ to simplify the triple integral of the positional encoding function over the frustum volume [S1].

## Sources
[S1] Exact-NeRF: An Exploration of a Precise Volumetric Parameterization for Neural Radiance Fields, http://arxiv.org/abs/2211.12285v2, fetched 2026-10-27
