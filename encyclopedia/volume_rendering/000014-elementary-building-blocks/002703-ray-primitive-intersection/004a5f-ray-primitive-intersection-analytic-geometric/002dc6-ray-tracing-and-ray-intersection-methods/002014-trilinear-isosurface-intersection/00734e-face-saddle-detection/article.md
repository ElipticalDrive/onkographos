# Face Saddle Detection

Also called: Bilinear face saddle criterion, Saddle Point Detection on Shared Face, Trilinear Face Saddle Detection

## Overview
Face Saddle Detection determines whether a critical point located on the shared face between two adjacent trilinear cells is a true saddle point of the piecewise trilinear interpolant or merely a regular point [S1]. On a shared face, the trilinear interpolant degenerates to a bilinear interpolant, which can exhibit a saddle that does not necessarily persist in the full 3D field [S1]. The method verifies whether the connectivity of the isosurface regions matches across the boundary, distinguishing true 3D saddles from false positives arising from the planar constraint of the face [S1].

## How it works
**Inputs:**
- Function values at the 8 vertices of two adjacent cells sharing a face [S1].
- The saddle (isosurface) value defining the critical point $p$ [S1].

**Outputs:**
- Boolean: `True` if $p$ is a saddle point of the trilinear interpolant; `False` otherwise [S1].

**Data Structures:**
The method requires the function values at the vertices of the two cells [S1]. Let the shared face be perpendicular to the $x$-axis [S1]. The vertices are labeled as follows [S1]:
- **Shared Face Vertices:** $A, B, C, D$. These are the four vertices of the face common to both cells [S1].
- **Adjacent Cell 1 Vertices:** $A_1, B_1, C_1, D_1$. These are the vertices of the first cell connected to $A, B, C, D$ respectively, extending in the positive $x$ direction [S1].
- **Adjacent Cell 2 Vertices:** $A_{-1}, B_{-1}, C_{-1}, D_{-1}$. These are the vertices of the second cell connected to $A, B, C, D$ respectively, extending in the negative $x$ direction [S1].

**Step-by-Step Procedure:**

1.  **Verify Bilinear Saddle:**
    Check if $p$ is a saddle point of the bilinear interpolant defined on the shared face [S1]. If $p$ is not a saddle of the face's bilinear interpolant, it is a regular point of the trilinear interpolant [S1].

2.  **Rotate Cell Notation:**
    Rotate the labeling of the vertices on the shared face such that vertices $A$ and $C$ have function values larger than the saddle value, and vertices $B$ and $D$ have function values smaller than the saddle value [S1]. This rotation ensures that $A_x + C_x - B_x - D_x > 0$ for small $x$ [S1].

3.  **Compute Connectivity Derivatives:**
    Calculate the derivative of the connectivity term $A_x C_x - B_x D_x$ with respect to $x$ at $x=0$ for both adjacent cells [S1]. This derivative determines the sign of the connectivity for infinitesimal $x$ [S1].
    For Cell 1 (positive $x$ direction), compute $S_1$:
    $$ S_1 = C(A_1 - A) + A(C_1 - C) - D(B_1 - B) - B(D_1 - D) $$
    For Cell 2 (negative $x$ direction), compute $S_2$:
    $$ S_2 = C(A_{-1} - A) + A(C_{-1} - C) - D(B_{-1} - B) - B(D_{-1} - D) $$
    The expression $A_x C_x - B_x D_x$ determines connectivity: if positive, negative values are connected; if negative, positive values are connected [S1]. The derivative at $x=0$ provides the sign of this term for infinitesimal $x$ [S1].

4.  **Check Sign Consistency:**
    Compare the signs of $S_1$ and $S_2$ [S1]. If the signs of $S_1$ and $S_2$ are identical, $p$ is a saddle point of the trilinear interpolant [S1]. Otherwise, $p$ is a regular point of the trilinear interpolant [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_face_saddle(A, B, C, D, A1, B1, C1, D1, A_minus1, B_minus1, C_minus1, D_minus1, saddle_value):
    """
    Determines if a point p on the shared face between two cells is a saddle point.
    
    Parameters:
    A, B, C, D: Function values at the shared face vertices.
    A1, B1, C1, D1: Function values at the vertices of the adjacent cell in the +x direction.
    A_minus1, B_minus1, C_minus1, D_minus1: Function values at the vertices of the adjacent cell in the -x direction.
    saddle_value: The isovalue defining the critical point p.
    
    Returns:
    True if p is a trilinear saddle, False otherwise.
    """
    # Step 1: Check if p is a bilinear saddle on the face.
    # A bilinear patch has a saddle if opposite corners have the same sign relative to the isovalue [G].
    rel_A, rel_B, rel_C, rel_D = A - saddle_value, B - saddle_value, C - saddle_value, D - saddle_value
    if (rel_A * rel_C <= 0) or (rel_B * rel_D >= 0):
        return False

    # Step 2: Rotate Cell Notation (implicit in parameter ordering)
    # Ensure A and C > saddle_value, B and D < saddle_value [S1].
    # This rotation ensures that Ax + Cx - Bx - Dx > 0 for small x [S1].

    # Step 3: Compute Connectivity Derivatives
    # Formula: C(A1 - A) + A(C1 - C) - D(B1 - B) - B(D1 - D) [S1]
    S1 = C * (A1 - A) + A * (C1 - C) - D * (B1 - B) - B * (D1 - D)

    # Formula: C(A-1 - A) + A(C-1 - C) - D(B-1 - B) - B(D-1 - D) [S1]
    S2 = C * (A_minus1 - A) + A * (C_minus1 - C) - D * (B_minus1 - B) - B * (D_minus1 - D)

    # Step 4: Check sign consistency
    # If S1 or S2 is 0, it implies bilinear variation in the cube, 
    # which is considered not possible if there are different values along edges [S1].
    if S1 == 0 or S2 == 0:
        return False

    sign_S1 = 1 if S1 > 0 else -1
    sign_S2 = 1 if S2 > 0 else -1
    
    # If signs match, p is a saddle; otherwise, it is a regular point [S1].
    return sign_S1 == sign_S2
```

**Parameters:**
- $A, C$: Function values on the shared face vertices that are larger than the saddle value [S1].
- $B, D$: Function values on the shared face vertices that are smaller than the saddle value [S1].
- $A_1, C_1, B_1, D_1$: Function values of the vertices in the first adjacent cell [S1].
- $A_{-1}, C_{-1}, B_{-1}, D_{-1}$: Function values of the vertices in the second adjacent cell [S1].

**Edge Cases and Pitfalls:**
- **Zero Derivative:** If the calculated derivative value ($S_1$ or $S_2$) is 0, it implies bilinear variation in the cube [S1]. The source states this is considered not possible if there are different values along edges [S1]. In implementation, this should be treated as a degenerate case returning `False`, as the sign is undefined [S1].
- **Sign Ambiguity:** The criterion relies on the strict sign of the derivatives [S1]. If the signs differ, the connectivity of positive/negative regions does not match across the face, meaning the point is not a critical point of the piecewise trilinear interpolant [S1].

## Operating characteristics
- **Time Complexity:** $O(1)$ per face saddle check, involving a constant number of arithmetic operations [G].
- **Memory Complexity:** $O(1)$, requiring no additional data structures beyond the vertex values [G].
- **Strengths:** Provides an exact topological classification of critical points on cell boundaries, which is crucial for correct isosurface extraction and topology preservation [S1]. It avoids the need for numerical refinement at these specific points [S1].
- **Limitations:** Requires access to the function values of both adjacent cells and their neighbors [S1]. It is only applicable to points lying exactly on the shared faces of the grid [S1].
- **When to use:** Use when extracting isosurfaces from trilinearly interpolated scalar fields and topological correctness is required, particularly when critical points may lie on cell boundaries [S1].

## Background
The method originates from the analysis of critical points in piecewise trilinear interpolation [S1]. It is formally stated as Lemma 4 in the work by [S1]. The lemma builds on the idea that a face saddle is a saddle of the trilinear interpolant if and only if the connectivity of the isosurface regions (positive and negative) is consistent across the shared face [S1]. This consistency is determined by the sign of the derivative of the connectivity term $A_x C_x - B_x D_x$ with respect to the axis perpendicular to the face [S1]. The work references Nielson and Hamann for the connectivity criterion and Chernyaev for the idea of using the derivative to determine connectivity direction [S1].

## Sources
[S1] Exploring Scalar Fields Using Critical Isovalues, https://escholarship.org/content/qt8h5134ht/qt8h5134ht.pdf?t=ptt27g, fetched 2026-10-27
