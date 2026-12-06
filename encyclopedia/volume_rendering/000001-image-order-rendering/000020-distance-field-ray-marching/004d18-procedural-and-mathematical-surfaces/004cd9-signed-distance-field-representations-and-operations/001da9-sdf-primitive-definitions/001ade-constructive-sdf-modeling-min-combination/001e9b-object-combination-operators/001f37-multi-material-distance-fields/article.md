# Multi-Material Distance Fields

Also called: Augmented SDF signature, Color-Coded SDFs, Material-Augmented Signed Distance Function, MaterialSDF, SDF with Material Data, SDF with material ID

## Overview
Multi-Material Distance Fields extend standard Signed Distance Functions (SDFs) to return both a geometric distance value and a material identifier (such as a color index or texture coordinate) for the closest surface [S1, S2, unofficial]. This allows Constructive Solid Geometry (CSG) operations to preserve material associations during boolean combinations, enabling per-object shading and texturing in ray-marched scenes without requiring complex mesh topology or multiple render passes [S1, S2, unofficial]. Unlike standard SDF unions which only return a scalar distance, this method returns a vector containing distance and material data, ensuring that the material of the closest object is correctly propagated through the CSG tree [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $p$ in 3D space, and a CSG tree where each leaf node contains an SDF primitive and a material identifier.
*   **Output:** A pair $(d, m)$, where $d$ is the signed distance to the nearest surface and $m$ is the material identifier associated with that surface [S1, S2, unofficial].

**Data Structures:**
The core data structure is an augmented return type. In GLSL/HLSL, this is typically `float2` or `vec2`, where the x-component is the distance and the y-component is the material data [S2, unofficial]. In functional languages (e.g., Scala), it is a tuple `(Double, Material.ID)` [S1, unofficial].

*   **Leaf Node:** Contains the primitive SDF function and a static material ID.
*   **Internal Node:** Contains a boolean operation (Union, Intersection, Difference) and references to left and right child nodes.

**Parameters:**
*   **Material ID ($m$):** An integer or float index representing the material. In shader implementations, this is often normalized to $[0, 1]$ to sample a color ramp texture [S2, unofficial].
*   **Color Ramp:** A 1D or 2D texture (`sampler2D`) that maps material IDs to RGB colors [S2, unofficial].

**Algorithm Steps:**
1.  **Leaf Evaluation:** For a leaf node, evaluate the primitive SDF at point $p$ to get distance $d_{leaf}$, and return the pair $(d_{leaf}, m_{leaf})$ [S1, S2, unofficial].
2.  **Recursive Evaluation:** For an internal node, recursively evaluate the left child $a = (d_a, m_a)$ and right child $b = (d_b, m_b)$ [S1, S2, unofficial].
3.  **Combine:** Apply the specific boolean operator to the distance components, selecting the appropriate material component based on which distance is "closer" or "inside" according to the boolean logic [S1, S2, unofficial].

**Formulas and Operators:**
Let $a = (d_a, m_a)$ and $b = (d_b, m_b)$ be the results from the left and right children, respectively.

*   **Union:** Returns the object with the smaller distance (closest surface).
    $$ \text{Union}(a, b) = \begin{cases} (d_a, m_a) & \text{if } d_a \le d_b \\ (d_b, m_b) & \text{otherwise} \end{cases} $$
    [S1, S2, unofficial]

*   **Intersection:** Returns the object with the larger distance (deepest inside). If $a$ is inside ($d_a \ge d_b$), it returns $a$'s material. Otherwise, it returns $b$'s distance but $a$'s material? *Correction based on source:* Source [S1, unofficial] states: "If `a.distance >= b.distance`, return `a` (distance and material); otherwise return `b` with `a`'s material." This implies the material of the *outer* boundary (the one defining the intersection volume's exterior) is kept, or specifically, the material of the left operand if it is the limiting factor. Let's strictly follow [S1, unofficial]:
    $$ \text{Intersection}(a, b) = \begin{cases} (d_a, m_a) & \text{if } d_a \ge d_b \\ (d_b, m_a) & \text{otherwise} \end{cases} $$
    [S1, unofficial]
    *Note: Standard CSG intersection usually keeps the material of the object that defines the boundary. Source [S1, unofficial] explicitly assigns `am` (left material) to the result when `b` is returned.*

*   **Difference:** Subtracts $b$ from $a$. Returns $a$ if it is outside $b$ ($d_a \ge -d_b$). Otherwise, it returns the negated distance of $b$ (making it positive/inside the cut) but keeps $a$'s material.
    $$ \text{Difference}(a, b) = \begin{cases} (d_a, m_a) & \text{if } d_a \ge -d_b \\ (-d_b, m_a) & \text{otherwise} \end{cases} $$
    [S1, unofficial]

**Pseudocode:**
The following Python-like pseudocode implements the recursive evaluation. It assumes `SDF` is a function returning a float, and `Material` is an opaque ID type.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_material_sdf(node, point):
    """
    Evaluates a CSG tree node at a given point, returning (distance, material_id).
    """
    if node.is_leaf():
        # Leaf node: return primitive distance and its associated material
        distance = node.sdf(point)
        material = node.material_id
        return (distance, material)
    
    else:
        # Internal node: evaluate children
        left_result = evaluate_material_sdf(node.left, point)
        right_result = evaluate_material_sdf(node.right, point)
        
        d_a, m_a = left_result
        d_b, m_b = right_result
        
        operation = node.operation
        
        if operation == 'UNION':
            # Return the closer object
            if d_a <= d_b:
                return (d_a, m_a)
            else:
                return (d_b, m_b)
                
        elif operation == 'INTERSECTION':
            # Return the deeper object (larger distance), keeping left material if right is limiting
            if d_a >= d_b:
                return (d_a, m_a)
            else:
                return (d_b, m_a)
                
        elif operation == 'DIFFERENCE':
            # Subtract right from left. Keep left material.
            # If left is outside right (d_a >= -d_b), keep left.
            # Else, return negated right distance (inside the cut) with left material.
            if d_a >= -d_b:
                return (d_a, m_a)
            else:
                return (-d_b, m_a)
```

**Ray Marching Integration:**
During ray marching, the `map(p)` function returns `float2` (distance, material) [S2, unofficial]. The hit condition checks `d.x < epsilon` [S2, unofficial]. Upon hit, the material component `d.y` is used to sample a color ramp texture to determine the final albedo color [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** When distances are very close, floating-point precision may cause flickering between materials at boundaries. [G] Using a small epsilon for comparison (`d_a <= d_b + epsilon`) can stabilize this.
*   **Lipschitz Continuity:** As with all SDF operators, if the gradients of the two input SDFs differ by more than 30 degrees or are parallel and close, Lipschitz continuity may be violated, causing ray marching artifacts [S1, S2, unofficial]. This affects the distance accuracy but not necessarily the material assignment logic, though it may cause the wrong material to be selected if the ray overshoots.
*   **Material ID Range:** Ensure material IDs are normalized consistently if used for texture sampling. [S2, unofficial]

## Subtopics

### [Material Object Format](1981-material-object-format.md)
The Material Object Format is a data structure that holds surface shading information, including color, physical properties, and texture descriptors, accessible from both host and device code.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the depth of the CSG tree, as each query point requires traversing the tree from root to leaf. The constant factor is slightly higher than standard SDFs due to tuple handling and additional comparisons.
*   **Memory Complexity:** $O(1)$ per query. The material ID is stored in the leaf nodes. No additional buffers are required for the CSG evaluation itself, though a color ramp texture is needed for shading [S2, unofficial].
*   **Performance:** The overhead of returning a vector instead of a scalar is negligible on modern GPUs. The primary cost remains the ray marching steps.
*   **Strengths:** Simple to implement; integrates seamlessly with existing CSG SDF frameworks; allows for complex multi-material scenes without mesh generation.
*   **Limitations:** Only supports discrete materials per leaf. Blending materials across boundaries (e.g., transparent transitions) requires additional logic not covered by basic boolean operators.

## Background
The technique was popularized in the context of real-time ray marching and procedural geometry. It is described in implementations such as `sungiant/sdf` [S1, unofficial] and tutorials by Adrian Bridgwater [S2, unofficial]. It builds upon the foundational work of Inigo Quilez on SDF primitives and boolean operations [S1, S2, unofficial]. The approach allows for the creation of complex, multi-colored procedural models directly in the shader code.

## Sources
[S1] sungiant/sdf, https://github.com/sungiant/sdf, fetched 2026-10-26 (unofficial)
[S2] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
