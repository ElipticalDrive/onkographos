# Layered Operator

Also called: L operator

## Overview
The Layered Operator is a unary SDF operation that embeds a set of existing phases $\mathcal{A}_i$ within a new outer layer $\mathcal{A}_{n+1}$ of thickness $t$, creating a distinct new phase [S1]. It generalizes standard SDF offsetting to multiphase environments and strictly adds a new phase index $n+1$ without modifying existing phase boundaries [S1].

## How it works
**Inputs:**
- A set of $n$ existing phase functions $\{\phi_{\mathcal{A}_1}, \dots, \phi_{\mathcal{A}_n}\}$ [S1].
- Thickness parameter $t > 0$ [S1].
- Optional blending radius $r > 0$ for smooth union mode [S1].

**Outputs:**
- The original $n$ phase functions unchanged [S1].
- A new phase function $\phi_{\mathcal{A}_{n+1}}$ representing the layer [S1].

**Data Structures:** Not given in the sources [G].

**Steps:**
1. Compute the signed distance to the complement of the union of all existing phases, denoted $\phi_{\mathcal{A}_0}$:
   $$ \phi_{\mathcal{A}_0}(\mathbf{x}) = -\min_{i \in [1, n]} \phi_{\mathcal{A}_i}(\mathbf{x}) $$
   [S1]. Here, $\phi_{\mathcal{A}_0}$ is negative inside the union of existing phases and positive outside.

2. Determine the mode of operation: Normal (standard union) or Smooth (smooth union with radius $r$) [S1].

3. Compute the new layer phase function $\phi_{\mathcal{A}_{n+1}}$:
   **Normal Mode:** The layer is defined as the offset of the complement of the existing union, intersected with the complement itself:
   $$ \mathcal{A}_{n+1} = I(\overline{\mathcal{A}}_0, t) \cap \mathcal{A}_0 $$
   [S1]. The resulting phase function is:
   $$ \phi_{\mathcal{A}_{n+1}}(\mathbf{x}) = \max(-\phi_{\mathcal{A}_0}(\mathbf{x}) - t, \phi_{\mathcal{A}_0}(\mathbf{x})) $$
   [S1].

   **Smooth Mode:** To obtain a smooth coating effect, replace the standard union with a smooth union $\cup^*$:
   $$ \mathcal{A}_{n+1} = I\left(\bigcup_{i \in [1, n]}^* \mathcal{A}_i, t\right) \cap \mathcal{A}_0 $$
   [S1]. The smooth union of two phases $i$ and $j$ with blending radius $r$ is defined as:
   $$ \phi_{\mathcal{A}_i \cup^* \mathcal{A}_j} = \min(\phi_{\mathcal{A}_i}, \phi_{\mathcal{A}_j}) - \frac{1}{6} r \left( \max\left(1 - \frac{|\phi_{\mathcal{A}_i} - \phi_{\mathcal{A}_j}|}{r}, 0\right) \right)^3 $$
   [S1]. For $n > 2$ phases, the smooth union is applied iteratively [G]. The resulting layer phase function is:
   $$ \phi_{\mathcal{A}_{n+1}}(\mathbf{x}) = \max(\phi_{\text{smooth\_union}}(\mathbf{x}) - t, \phi_{\mathcal{A}_0}(\mathbf{x})) $$
   [S1, G].

**Parameters:**
- $t$: Thickness of the new layer [S1].
- $r$: Blending radius for the smooth union operator [S1].

**Edge Cases and Pitfalls:** Not given in the sources [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def layered_operator(phases, thickness, smooth=False, radius=0.0):
    """
    Computes the new layer phase function for a set of existing phases.
    
    Args:
        phases: List of callable functions phi_i(x) returning signed distance.
        thickness: Float, thickness of the new layer (t > 0).
        smooth: Boolean, whether to use smooth union.
        radius: Float, blending radius for smooth union (r > 0, ignored if smooth=False).
        
    Returns:
        A callable function phi_new(x) for the new layer phase.
    """
    n = len(phases)
    
    def phi_A0(x):
        """Compute phi_A0 = -min(phi_i) for all i in [1, n]"""
        return -min(p(x) for p in phases)

    if not smooth:
        def phi_new(x):
            a0 = phi_A0(x)
            # Normal mode: phi_{n+1} = max(-phi_A0 - t, phi_A0)
            return max(-a0 - thickness, a0)
    else:
        # Helper for smooth union of two phases
        def smooth_union_two(a, b, r):
            m = min(a, b)
            diff = abs(a - b)
            blend = max(1.0 - diff / r, 0.0)
            return m - (1.0 / 6.0) * r * (blend ** 3)

        def phi_smooth_union(x):
            """Compute smooth union of all phases iteratively"""
            if n == 0:
                return float('inf')  # Guard for empty input [G]
            cur = phases[0](x)
            for i in range(1, n):
                cur = smooth_union_two(cur, phases[i](x), radius)
            return cur

        def phi_new(x):
            # Smooth mode: offset of smooth union intersected with standard complement
            a0 = phi_A0(x)
            s_u = phi_smooth_union(x)
            return max(s_u - thickness, a0)

    return phi_new
```

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Allows incremental construction of complex multiphase objects by adding layers without modifying existing phase definitions [S1]. Efficient for creating coatings or shells around existing geometry [S1].
- **Limitations:** The layer thickness $t$ is uniform in the normal mode. In smooth mode, the blending radius $r$ affects the shape of the layer near phase boundaries, which may require tuning [S1].
- **When to use:** When designing objects with distinct outer coatings or shells that encapsulate multiple internal phases [S1].
- **When not to use:** Not given in the sources [G].

## Background
The layered operator, denoted as $L$, is a unary operator directly derived from the under operator [S1]. It generalizes standard SDF offsetting to multiphase layers [S1]. The concept of incrementally layering shapes for complex object design was previously explored by Cutler et al. [2002] [S1]. The smooth union operator used in the smooth mode is attributed to Dekkers et al. [2004] [S1].

## Sources
[S1] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26
