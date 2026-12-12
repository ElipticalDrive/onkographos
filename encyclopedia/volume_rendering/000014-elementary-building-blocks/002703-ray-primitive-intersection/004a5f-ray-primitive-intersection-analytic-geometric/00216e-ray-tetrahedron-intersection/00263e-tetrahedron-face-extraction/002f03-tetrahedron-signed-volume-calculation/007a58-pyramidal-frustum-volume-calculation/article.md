# Pyramidal Frustum Volume Calculation


## Overview
This method calculates the exact volume of a pyramidal frustum by applying the divergence theorem to sum surface integrals over its triangularized faces [S1]. It solves the problem of obtaining a precise volume denominator for volumetric parameterizations in neural radiance fields, where the pixel footprint forms a rectangular pyramidal frustum [S1].

## How it works
**Inputs:**
- A set of 8 vertices $\mathcal{V} = \{\mathbf{v}_i\}_{i=1}^8$ defining the pyramidal frustum [S1].
- A set of 6 quadrilateral faces $\mathcal{F} = \{f_j\}_{j=1}^6$ defining the boundary [S1].

**Outputs:**
- A scalar volume $V$ [S1].

**Data Structures:**
- Triangular faces $\mathcal{T}$: Derived by splitting each quadrilateral face $f_j$ into two triangles [S1]. Each triangle $\tau \in \mathcal{T}$ is defined by three vertices $\mathbf{P}_{\tau,0}, \mathbf{P}_{\tau,1}, \mathbf{P}_{\tau,2}$ [S1].

**Steps:**
1. **Triangulation**: Decompose the 6 quadrilateral faces of the frustum into a set of triangular faces $\mathcal{T}$ [S1].
2. **Edge Calculation**: For each triangle $\tau$, compute two edge vectors originating from the first vertex $\mathbf{P}_{\tau,0}$:
   $$ \mathbf{E}_{\tau,1} = \mathbf{P}_{\tau,1} - \mathbf{P}_{\tau,0} $$
   $$ \mathbf{E}_{\tau,2} = \mathbf{P}_{\tau,2} - \mathbf{P}_{\tau,0} $$
3. **Normal Vector Calculation**: Compute the unnormalized normal vector $\mathbf{N}_{\tau}$ for each triangle using the cross product:
   $$ \mathbf{N}_{\tau} = \mathbf{E}_{\tau,1} \times \mathbf{E}_{\tau,2} $$
4. **Volume Summation**: Calculate the total volume by summing the dot product of the first vertex and the normal vector for all triangles, scaled by $1/6$:
   $$ V = \frac{1}{6} \sum_{\tau \in \mathcal{T}} \mathbf{P}_{\tau,0}^\top \mathbf{N}_{\tau} $$

**Derivation Details:**
The method is derived from the divergence theorem:
$$ \iiint \nabla \cdot \mathbf{F} dV = \oint_{\partial S} \mathbf{F} \cdot d\mathbf{S} $$
Using $\mathbf{F} = \frac{1}{3} [x, y, z]^\top$, the volume is:
$$ V = \frac{1}{3} \oint_{\partial S} [x, y, z] d\mathbf{S} $$
The surface integral is split into triangular faces $\tau$ [S1]. Points on a triangle are parameterized as $\mathbf{P}_{\tau}(u, v) = \mathbf{P}_{\tau,0} + u \mathbf{E}_{\tau,1} + v \mathbf{E}_{\tau,2}$ for $0 \leq u, v$ and $u+v \leq 1$ [S1]. The differential surface element is $d\mathbf{S} = (\mathbf{E}_{\tau,1} \times \mathbf{E}_{\tau,2}) dudv = \mathbf{N}_{\tau} dudv$ [S1]. Substituting this into the integral:
$$ V = \frac{1}{3} \sum_{\tau \in \mathcal{T}} \int_0^1 \int_0^{1-v} \mathbf{P}_{\tau}(u, v)^\top \mathbf{N}_{\tau} dudv $$
Since $\mathbf{P}_{\tau}(u, v)^\top \mathbf{N}_{\tau}$ is constant for a planar triangle (specifically equal to $\mathbf{P}_{\tau,0}^\top \mathbf{N}_{\tau}$), the integral simplifies to the area of the parameter domain ($1/2$), yielding the final formula $V = \frac{1}{6} \sum_{\tau \in \mathcal{T}} \mathbf{P}_{\tau,0}^\top \mathbf{N}_{\tau}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_pyramidal_frustum_volume(vertices, faces):
    """
    Calculate volume of a pyramidal frustum using the divergence theorem.
    
    Args:
        vertices: List of 8 3D points (lists or arrays).
        faces: List of 6 quadrilaterals, each defined by 4 vertex indices.
        
    Returns:
        float: The volume of the frustum.
    """
    total_volume = 0.0
    
    for quad in faces:
        # Split quadrilateral into two triangles: (0,1,2) and (0,2,3)
        p0 = vertices[quad[0]]
        p1 = vertices[quad[1]]
        p2 = vertices[quad[2]]
        p3 = vertices[quad[3]]
        
        # Triangle 1: vertices p0, p1, p2
        e1_1 = [p1[i] - p0[i] for i in range(3)]
        e1_2 = [p2[i] - p0[i] for i in range(3)]
        n1 = cross(e1_1, e1_2)
        total_volume += dot(p0, n1)
        
        # Triangle 2: vertices p0, p2, p3
        e2_1 = [p2[i] - p0[i] for i in range(3)]
        e2_2 = [p3[i] - p0[i] for i in range(3)]
        n2 = cross(e2_1, e2_2)
        total_volume += dot(p0, n2)
        
    return total_volume / 6.0

def cross(a, b):
    return [
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ]

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
```

## Subtopics

### [Analytical EIPE for Square Pyramids](24445-analytical-eipe-for-square-pyramids.md)
Provides a closed-form formulation for Exact Integral Positional Encoding (EIPE) specifically for square pyramidal frustums. It avoids decomposing the volume into triangular faces, offering a direct alternative to the face-based summation approach used here. Choose this when integrating positional encoding functions is required rather than just the volume scalar.

## Operating characteristics
Not given in the sources.

## Background
The method originates from "Exact-NeRF: An Exploration of a Precise Volumetric Parameterization for Neural Radiance Fields" [S1]. It addresses the need for precise volumetric parameterization in neural rendering, where the volume of the ray segment within a pixel's footprint (a pyramidal frustum) is required for normalization [S1]. The approach leverages the divergence theorem to convert a volume integral into a surface integral over the frustum's boundary [S1].

## Sources
[S1] Exact-NeRF: An Exploration of a Precise Volumetric Parameterization for Neural Radiance Fields, http://arxiv.org/abs/2211.12285v2, fetched 2026-10-27
