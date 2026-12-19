# Multi-Material Distance Fields

Also called: Augmented SDF signature, Color-Coded SDFs, Material-Augmented Signed Distance Function, SDF with Material Data, SDF with material ID

## Overview
Multi-Material Distance Fields extend standard Signed Distance Functions (SDFs) to return both a geometric distance value and a material identifier for the closest surface [S1, S2, unofficial]. This allows Constructive Solid Geometry (CSG) operations to preserve material associations during boolean combinations, enabling per-object shading in ray-marched scenes [S1, S2, unofficial]. Unlike standard SDF unions that return only a scalar distance, this method returns a vector containing distance and material data, ensuring the correct material propagates through the CSG tree [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $p$ in 3D space, and a CSG tree where each leaf node contains an SDF primitive and a material identifier [S1, S2, unofficial].
*   **Output:** A pair $(d, m)$, where $d$ is the signed distance to the nearest surface and $m$ is the material identifier associated with that surface [S1, S2, unofficial].

**Data Structures:**
The core data structure is an augmented return type [S1, S2, unofficial]. In GLSL/HLSL, this is typically `float2` where the x-component is the distance and the y-component is the material data (e.g., a color index) [S2, unofficial]. In functional languages like Scala, it is defined as `type MaterialSDF = Vector => (Double, Material.ID)` [S1, unofficial]. A leaf node contains the primitive SDF function and a static material ID [S1, unofficial]. An internal node contains a boolean operation and references to left and right child nodes [S1, unofficial].

**Parameters:**
*   **Material ID ($m$):** A value representing the material, typically normalized to $[0, 1]$ in shader examples to index a color ramp [S2, unofficial].
*   **Color Ramp:** A `sampler2D` texture that maps material IDs to RGB colors [S2, unofficial].

**Algorithm Steps:**
1.  **Leaf Evaluation:** For a leaf node, evaluate the primitive SDF at point $p$ to get distance $d_{leaf}$, and return the pair $(d_{leaf}, m_{leaf})$ [S1, S2, unofficial].
2.  **Recursive Evaluation:** For an internal node, recursively evaluate the left child $a = (d_a, m_a)$ and right child $b = (d_b, m_b)$ [S1, S2, unofficial].
3.  **Combine:** Apply the specific boolean operator to the distance components, selecting the appropriate material component based on which distance is closer or inside according to the boolean logic [S1, S2, unofficial].

**Formulas and Operators:**
Let $a = (d_a, m_a)$ and $b = (d_b, m_b)$ be the results from the left and right children, respectively [S1, unofficial].

*   **Union:** Returns the object with the smaller distance (closest surface).
    $$ \text{Union}(a, b) = \begin{cases} (d_a, m_a) & \text{if } d_a \le d_b \\ (d_b, m_b) & \text{otherwise} \end{cases} $$
    [S1, S2, unofficial]

*   **Intersection:** Returns the object with the larger distance (deepest inside). If $a$ is inside ($d_a \ge d_b$), it returns $a$'s distance and material [S1, unofficial]. Otherwise, it returns $b$'s distance but $a$'s material [S1, unofficial].
    $$ \text{Intersection}(a, b) = \begin{cases} (d_a, m_a) & \text{if } d_a \ge d_b \\ (d_b, m_a) & \text{otherwise} \end{cases} $$
    [S1, unofficial]

*   **Difference:** Subtracts $b$ from $a$. Returns $a$ if it is outside $b$ ($d_a \ge -d_b$) [S1, unofficial]. Otherwise, it returns the negated distance of $b$ (making it positive/inside the cut) but keeps $a$'s material [S1, unofficial].
    $$ \text{Difference}(a, b) = \begin{cases} (d_a, m_a) & \text{if } d_a \ge -d_b \\ (-d_b, m_a) & \text{otherwise} \end{cases} $$
    [S1, unofficial]

**Pseudocode:**
The following Python-like pseudocode implements the recursive evaluation [S1, unofficial]. It assumes `SDF` is a function returning a float, and `Material` is an opaque ID type [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_material_sdf(node, point):
    """
    Evaluates a CSG tree node at a given point, returning (distance, material_id).
    """
    if node.is_leaf():
        distance = node.sdf(point)
        material = node.material_id
        return (distance, material)
    
    left_result = evaluate_material_sdf(node.left, point)
    right_result = evaluate_material_sdf(node.right, point)
    
    d_a, m_a = left_result
    d_b, m_b = right_result
    
    operation = node.operation
    
    if operation == 'UNION':
        return (d_a, m_a) if d_a <= d_b else (d_b, m_b)
    elif operation == 'INTERSECTION':
        return (d_a, m_a) if d_a >= d_b else (d_b, m_a)
    elif operation == 'DIFFERENCE':
        return (d_a, m_a) if d_a >= -d_b else (-d_b, m_a)
```

**Ray Marching Integration:**
During ray marching, the `map(p)` function returns `float2` containing the distance and material data [S2, unofficial]. The hit condition checks `d.x < 0.001` [S2, unofficial]. Upon hit, the material component `d.y` is used to sample a color ramp texture to determine the final albedo color [S2, unofficial].

**Edge Cases and Pitfalls:**
Not given in the sources. [S1, S2, unofficial]

## Subtopics

### [Material Object Format](1981-material-object-format.md)
The Material Object Format is a data structure that holds surface shading information, including color, physical properties, and texture descriptors, accessible from both host and device code. It distinguishes itself by explicitly separating geometric displacement from shading calculations and by managing texture projection modes and normal deflection scaling. Choose it when you need to decouple geometric heightmaps from material shading logic in a procedural pipeline.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, S2, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, S2, unofficial]
*   **Measured Performance:** Not given in the sources. [S1, S2, unofficial]
*   **Scaling:** Not given in the sources. [S1, S2, unofficial]
*   **Strengths:** Not given in the sources. [S1, S2, unofficial]
*   **Limitations:** Not given in the sources. [S1, S2, unofficial]

## Background
The technique was introduced to extend standard SDFs for CSG scenes with per-object material assignment [S1, S2, unofficial]. It is implemented in open-source projects like `sungiant/sdf` [S1, unofficial] and documented in tutorials by Adrian Bridgwater [S2, unofficial]. It builds upon foundational SDF ray marching techniques and procedural geometry workflows [S1, S2, unofficial].

## Sources
[S1] sungiant/sdf, https://github.com/sungiant/sdf, fetched 2026-10-26 (unofficial)
[S2] Raymarching Distance Fields: Concepts and Implementation ..., https://adrianb.io/2016/10/01/raymarching.html, fetched 2026-10-27 (unofficial)
