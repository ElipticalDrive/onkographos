# Contraction process

Also called: Curve contraction, Discrete contraction

## Overview
The contraction process is a topological operation applied to non-normal boundary curves on a tetrahedron to transform them into normal curves [S1]. It solves the problem of analyzing the intersection properties of complex, non-normal surface configurations by reducing them to simpler, normal cases where intersection proofs are established [S1]. Unlike the reverse operation, which generates complexity, contraction strictly reduces the "non-normality" of a curve by eliminating scoops, preserving the intersection-free property of the underlying surface throughout the transformation [S1].

## How it works
**Inputs:** A non-normal boundary curve $\gamma$ defined on the boundary of a tetrahedron [S1].
**Outputs:** A normal boundary curve $\gamma'$ derived from $\gamma$ [S1].
**Data Structures:** The curve $\gamma$ is represented by its intersection segments with the tetrahedron's edges and faces [S1]. A "scoop" is defined as a segment of the curve running along an edge of the tetrahedron [S1]. The state of the curve is determined by the presence of these scoops [S1].
**Numbered Steps:**
1. Identify edges of the tetrahedron where $\gamma$ has a scoop (a segment running along an edge) [S1].
2. Reduce the edge coordinate by 2 for each identified edge [S1].
3. Repeat steps 1 and 2 until $\gamma$ becomes normal [S1].
**Formulas:** $c_{\text{new}} = c_{\text{old}} - 2$, where $c$ is the edge coordinate [S1].
**Parameters:** The reduction step size is fixed at 2 [S1].
**Edge Cases and Pitfalls:** During contraction, smeared polygons either remain smeared or are removed entirely [S1]. No new intersections arise, and no existing intersections are removed [S1]. This preserves the intersection-free property: if the surface for $\gamma$ does not intersect other surfaces, it remains intersection-free at every stage of the contraction process [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def contraction_process(curve):
    # curve tracks intersection segments on tetrahedron edges and faces
    while not is_normal(curve):  # [G] Standard check for normal boundary curve state
        for edge in tetrahedron_edges:
            if has_scoop(curve, edge):  # [G] Check if curve runs along the edge
                reduce_edge_coordinate(edge, 2)  # [G] Decrease edge coordinate by 2
    return curve
```

## Subtopics

### Reverse contraction operation
The reverse contraction operation is the inverse of the contraction process, applied to normal diagonal curves to generate non-normal configurations with scoops [S1]. It starts from a normal $(2k_1, 2k_2)$ diagonal curve pattern on the tetrahedron boundary [S1]. The operation pulls a corner segment towards one of its neighboring edges on the face, creating a new scoop on each neighboring face [S1]. A key pitfall is that pulling a scoop towards the opposite edge can trap it between a vertex and a corner cut, preventing convergence to an as-normal-as-possible configuration [S1]. Such sequences must be neglected if only valid final configurations are required [S1].

## Operating characteristics
Time and memory complexity: Not given in the sources.
Measured performance and scaling: Not given in the sources.
Strengths and limitations: The method preserves the intersection-free property of the underlying surface throughout the transformation, making it reliable for topological proofs [S1]. It is strictly a reduction tool and does not generate new intersections [S1].
When to use it: Use it when analyzing the intersection properties of complex, non-normal surface configurations by reducing them to simpler, normal cases [S1].

## Background
Origin: Defined as Definition D.5 in the source material [S1].
History and development: Not given in the sources.
Where it is used: It is used extensively in the section on intersection-free arguments to handle non-normal boundary curves and prove that non-normal surfaces do not intersect other surfaces [S1]. The method relies on the properties of "smeared polygons" and "scoops" to maintain topological integrity during the reduction from non-normal to normal states [S1].

## Sources
[S1] Subgrid Marching Tetrahedra, https://arxiv.org/abs/2606.00454v1, fetched 2026-10-26
