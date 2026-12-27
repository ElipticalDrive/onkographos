# Principal Curvature Direction Estimation

Also called: Discrete Curvature Estimation (Monga et al.), Monga's algorithm

## Overview
A method to compute principal curvature directions in 3D scalar fields faster than extremal value quadratic forms, by computing an orthonormal basis for the gradient and solving for the angle $\theta$ [S1, unofficial]. It sets itself apart from sibling methods like [Lambertian Shading with Gradient Normals](1229-lambertian-shading-with-gradient-normals.md) by providing directional curvature information rather than just surface orientation, enabling consistent field line tracing for visualization [S1, unofficial].

## How it works
**Inputs:**
- Scalar field $F(x, y, z)$ and its derivatives [S1, unofficial].
- Gradient vector $G = \nabla F = (g_0, g_1, g_2)^T$ [S1, unofficial].
- Hessian matrix $D^2 F$ containing second derivatives of $F$ [S1, unofficial].

**Outputs:**
- Principal curvature direction angle $\theta$ in the plane orthogonal to $G$ [S1, unofficial].
- Orthonormal basis vectors $h$ and $f$ defining this plane [S1, unofficial].

**Data Structures:**
- Vectors $G, h, f$ are 3D floating-point vectors [S1, unofficial].
- Matrix $P$ is a $3 \times 3$ orthonormal matrix [S1, unofficial].

**Steps:**
1. **Compute Gradient Normals:** Calculate the gradient $G = (g_0, g_1, g_2)^T$ and the intermediate scalar $\gamma = \sqrt{g_0^2 + g_1^2}$ [S1, unofficial].
2. **Construct Orthonormal Basis:** Compute the orthonormal matrix $P$ that rotates the first basis vector into the direction of $G$ [S1, unofficial]. The matrix is defined as:
   $$P = \begin{pmatrix} \frac{g_0}{\|G\|} & \frac{g_1}{\gamma} & \frac{g_2 \cdot g_0}{\gamma \cdot \|G\|} \\ \frac{g_1}{\|G\|} & -\frac{g_0}{\gamma} & \frac{g_2 \cdot g_1}{\gamma \cdot \|G\|} \\ \frac{g_2}{\|G\|} & 0 & \frac{\gamma}{\|G\|} \end{pmatrix}$$
   Let $h = (\frac{g_1}{\gamma}, -\frac{g_0}{\gamma}, 0)^T$ and $f = (\frac{g_2 g_0}{\gamma \|G\|}, \frac{g_2 g_1}{\gamma \|G\|}, \frac{\gamma}{\|G\|})^T$ [S1, unofficial].
3. **Handle Degenerate Gradient:** If $\gamma = 0$ (i.e., $g_0 = 0$ and $g_1 = 0$), the construction of $h$ and $f$ fails due to division by zero [S1, unofficial]. Use a standard basis aligned with the coordinate axes instead [S1, unofficial].
4. **Solve for Principal Angle:** Any vector $v$ in the orthogonal complement of $G$ can be expressed as $v = h \cos \theta + f \sin \theta$ [S1, unofficial]. The principal curvature direction corresponds to the angle $\theta$ where the derivative of the normal curvature $\kappa_v$ with respect to $\theta$ vanishes [S1, unofficial]. Solve for $\theta$ using:
   $$\tan 2\theta = \frac{2 \cdot h'(D^2 F)f}{h'(D^2 F)h - f'(D^2 F)f}$$
   where $h'(D^2 F)f$ denotes the second derivative of the scalar field $F$ in the direction of the basis vectors [S1, unofficial]. Use `atan2(2 * cross_term, diff_terms)` to compute $2\theta$, then divide by 2 to get $\theta$ [G]. This ensures the correct quadrant for $2\theta$ [G].
5. **Resolve Orientation Ambiguity:** The solution for $\theta$ is inherently ambiguous up to $\pi$ (direction vs. opposite direction) [S1, unofficial]. The algorithm only solves for $\theta \in (-\pi/2, +\pi/2)$, causing curvature directions to flip 180 degrees along field lines [S1, unofficial]. To achieve consistent orientation for tracing (e.g., for rendering oriented strokes), use a heuristic with a globally defined reference field (e.g., cylindrical) to align directions continuously along path lines [S1, unofficial].

**Parameters:**
- Filter width for differentiation operator: Can be increased at umbilical points to obtain meaningful curvatures [S1, unofficial].

**Edge Cases and Pitfalls:**
- **$\gamma = 0$:** Matrix construction fails. Use standard basis [S1, unofficial].
- **Umbilical Points:** At locally flat or spherical surfaces, the denominator $h'(D^2 F)h - f'(D^2 F)f$ vanishes [S1, unofficial]. Handle by increasing the filter width of the differentiation operator [S1, unofficial].
- **Orientation Flips:** The method does not guarantee consistent global orientation [S1, unofficial]. A heuristic reference field is required for consistent tracing [S1, unofficial].

## Subtopics

### [Discrete Gaussian Curvature Estimation](14915-discrete-gaussian-curvature-estimation.md)
Classifies surface vertices as elliptic or hyperbolic by comparing the sum of inner angles of adjacent faces around a vertex to $2\pi$.

## Operating characteristics
- **Time Complexity:** Faster than extremal value quadratic forms [S1, unofficial].
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Computationally efficient for 3D scalar fields; allows feeding any suitable method for partial derivatives [S1, unofficial].
- **Limitations:** Requires heuristic for consistent orientation; fails at umbilical points without modification; fails when $\gamma=0$ [S1, unofficial].
- **When to Use:** When principal curvature directions are needed for visualization and performance is critical [S1, unofficial].
- **When Not to Use:** When consistent global orientation is required without applying a heuristic reference field [S1, unofficial].

## Background
Originated from Monga et al. [26] as described in [S1, unofficial]. It was developed to provide a considerably faster method for computing principal directions in three-dimensional scalar fields compared to the numerical complexity of extremal value quadratic forms [S1, unofficial].

## Sources
[S1] Interactive volume illustration, https://openalex.org/W2147354080, fetched 2026-10-27 (unofficial)
