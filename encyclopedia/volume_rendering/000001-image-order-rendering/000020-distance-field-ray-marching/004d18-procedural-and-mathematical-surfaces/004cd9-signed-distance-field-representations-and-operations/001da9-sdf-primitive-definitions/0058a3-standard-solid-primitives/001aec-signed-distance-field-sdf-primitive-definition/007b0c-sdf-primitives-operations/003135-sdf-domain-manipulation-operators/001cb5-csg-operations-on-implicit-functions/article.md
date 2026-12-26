# CSG Operations on Implicit Functions

Also called: CSG Operations, Boolean SDF operators, SDF Boolean Operators, SDF Boolean Operations, CSG implicit surfaces, Constructive Solid Geometry with SDFs, CSG with SDFs, CSG SDF combination, CSG Operations for SDFs

## Overview
CSG Operations on Implicit Functions combine multiple Signed Distance Functions (SDFs) into a single implicit function using Boolean logic (Union, Intersection, Difference) [S1][S2, S3, S7, unofficial]. This method solves the problem of defining complex composite shapes from simple primitives within a volumetric or ray-marched context [S1][S7, unofficial]. It differs from sibling methods like [SDF Rounding](1829-sdf-rounding.md) and [Elongation](2440-elongation.md) by operating directly on the scalar field values rather than modifying the input position vector $\mathbf{p}$ [S3, unofficial][S8].

## How it works
**Inputs and Outputs:**
*   **Continuous context:** Input consists of two SDF values $f(\mathbf{p})$ and $g(\mathbf{p})$ at a query point $\mathbf{p} \in \mathbb{R}^3$, or a tree of SDF primitives [S3, S2, unofficial]. Output is a combined SDF value $h(\mathbf{p})$ representing the Boolean result [S3, unofficial].
*   **Discrete context:** Input consists of a grid of material indices and edge data representing volumetric terrain [S1]. Output is combined discrete Hermite data (material grids and edge arrays) [S1].

**Data Structures:**
*   **Continuous:** A recursive tree structure where each node contains an `operation` enum (`Union`, `Intersection`, `Difference`) and pointers to two child nodes (left and right) [S2, S4, unofficial]. Leaf nodes contain the base SDF function and an optional material ID [S2, unofficial].
*   **Discrete:** A material grid storing material indices, and separate arrays for edge data (starting grid point indices, intersection normals, Zero Crossing positions) sorted by axis [S1].

**Steps:**
1. Evaluate child SDFs at the query point $\mathbf{p}$ [S2, unofficial].
2. Apply the Boolean operator to the returned distances [S2, S3, unofficial].
3. For discrete generation, calculate world positions from grid indices using $\vec{offset} = (x \cdot s/n, y \cdot s/n, z \cdot s/n)$, sample the SDF, and update material indices [S1].
4. Generate edge data by checking material changes along X, Y, Z axes using fixed offsets, then apply Zero Crossing approximation to obtain surface intersection data [S1].
5. Combine generated data with existing data: Union overrides materials/edges, Difference sets B's materials to air and inverts normals, Intersection keeps only overlapping solids [S1].

**Formulas:**
The Boolean operations map directly to mathematical operators on the signed distance values [S1][S3, unofficial][S8][S10, S13, unofficial]:
1. **Union ($A \cup B$):** The distance to the union is the minimum of the individual distances [S9, S10, S12, S13, unofficial]. A point is inside the union if it is inside either shape [S14, unofficial].
   $$ h(\mathbf{p}) = \min(f(\mathbf{p}), g(\mathbf{p})) $$
2. **Intersection ($A \cap B$):** The distance to the intersection is the maximum of the individual distances [S9, S10, S12, S13, unofficial]. A point is inside the intersection only if it is inside both shapes [S14, unofficial]. This yields a signed distance *bound*, not necessarily the exact distance, because the closest point in the intersection may not be the closest point in either individual shape [S8].
   $$ h(\mathbf{p}) = \max(f(\mathbf{p}), g(\mathbf{p})) $$
3. **Difference ($A \setminus B$):** Also known as Subtraction [S10, S11, unofficial]. This is equivalent to intersecting $A$ with the complement of $B$ [S8][S14, unofficial]. The complement of an SDF is obtained by negating its value [S1][S3, unofficial].
   $$ h(\mathbf{p}) = \max(f(\mathbf{p}), -g(\mathbf{p})) $$
4. **XOR:** Exclusive OR [S10, unofficial].
   $$ h(\mathbf{p}) = \max(\min(f(\mathbf{p}), g(\mathbf{p})), -\max(f(\mathbf{p}), g(\mathbf{p}))) $$

**Parameters:**
*   `k` (Smooth Union blending factor): Determines the radius of the smooth fillet between shapes. Typical values range from $0.1$ to $1.0$ [S4, unofficial].
*   `inside_positive`: Boolean flag indicating whether positive values represent the interior of the shape, used to invert the output in wrapper methods [S15, unofficial].

**Edge Cases and Pitfalls:**
*   **Scaling:** Scaling an SDF requires scaling the input coordinates by the inverse of the scale factor and scaling the output distance by the scale factor to maintain correct distance values [S3, unofficial].
*   **Subtraction Artefacts:** The formula $\max(-a, b)$ is exact only when the surface of $A$ is entirely contained within $B$ [S12, unofficial]. If $A$ pokes through the boundary of $B$, the resulting SDF is not Lipschitz-1, and sphere marching may skip surfaces. An EPSILON correction or tightened step size is required in those regions [S12, unofficial].
*   **DeMorgan’s Theorem:** DeMorgan’s theorem (intersection = complement of union of complements) does not work directly with min/max operators for distance bounds because the minimum operator is not complemented properly. Using `max` for intersection ensures the bound holds [S8].
*   **Material Boundaries:** Standard polygonizers do not consider materials, leading to drastic color changes between vertices at CSG boundaries. Material changes must be treated as surface boundaries (inside/outside changes) to separate colors correctly [S14, unofficial].

**Pseudocode:**
The following Python-like pseudocode implements the recursive evaluation of a CSG tree and a standard sphere marcher.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

EPSILON = 1e-4
MAX_STEPS = 100
MAX_DIST = 100.0

class SDFNode:
    """Base class for CSG tree nodes."""
    def evaluate(self, p):
        raise NotImplementedError

class LeafNode(SDFNode):
    """Represents a primitive SDF."""
    def __init__(self, sdf_func):
        self.sdf = sdf_func

    def evaluate(self, p):
        return self.sdf(p)

class BinaryNode(SDFNode):
    """Represents a Boolean operation between two child nodes."""
    def __init__(self, left, right, operation):
        self.left = left
        self.right = right
        self.operation = operation

    def evaluate(self, p):
        a = self.left.evaluate(p)
        b = self.right.evaluate(p)
        
        if self.operation == 'Union':
            return min(a, b)
        elif self.operation == 'Intersection':
            return max(a, b)
        elif self.operation == 'Difference':
            return max(a, -b)
        else:
            raise ValueError(f"Unknown operation: {self.operation}")

def ray_march(root_node, origin, direction, max_steps=MAX_STEPS, max_dist=MAX_DIST):
    """
    Standard sphere marcher for CSG SDF trees.
    Uses max(dist, 0.0) for standard forward stepping [G].
    Note: For Difference operations, max(a, -b) may not be Lipschitz-1 
    if shapes intersect, requiring a tighter step or EPSILON correction [S12, unofficial].
    """
    t = 0.0
    for _ in range(max_steps):
        if t > max_dist:
            return -1.0
        p = (origin[0] + t * direction[0],
             origin[1] + t * direction[1],
             origin[2] + t * direction[2])
        dist = root_node.evaluate(p)
        if dist < EPSILON:
            return t
        t += max(dist, 0.0)
    return -1.0

# Example: Union of a Sphere and a Box
def sphere_sdf(p, center=(0,0,0), radius=1.0):
    return math.sqrt(sum((c - coord)**2 for coord, c in zip(p, center))) - radius

def box_sdf(p, half_size=(1,1,1)):
    dx = max(abs(p[0]) - half_size[0], 0.0)
    dy = max(abs(p[1]) - half_size[1], 0.0)
    dz = max(abs(p[2]) - half_size[2], 0.0)
    return math.sqrt(dx**2 + dy**2 + dz**2)

# Build tree: Union(Sphere, Box)
sphere = LeafNode(sphere_sdf)
box = LeafNode(box_sdf)
union_node = BinaryNode(sphere, box, 'Union')

# Evaluate
point = (0.5, 0.5, 0.5)
distance = union_node.evaluate(point)

# Ray march example
origin = (0.0, 0.0, -5.0)
direction = (0.0, 0.0, 1.0)
hit_dist = ray_march(union_node, origin, direction)
```

## Subtopics

### [Constructive Solid Geometry (CSG) on Level Sets](1627-constructive-solid-geometry-csg-on-level-sets.md)
Constructive Solid Geometry (CSG) on Level Sets combines multiple implicit functions (typically Signed Distance Fields, SDFs) into a single implicit function using Boolean operations (Union, Intersection, Difference). This method solves the problem of defining complex composite shapes from simple primitives within a volumetric or ray-marched context [G]. It differs from the [Stack-Based SDF Editor](1696-stack-based-sdf-editor.md) by focusing on the mathematical composition of scalar fields or classification maps rather than a procedural stack-based evaluation, and it differs from [CSG Operations on Implicit Functions](1329-csg-operations-on-implicit-functions.md) by providing specific implementation strategies for discrete voxel buffers and classification look-up tables [G].

### [Stack-Based SDF Editor](1696-stack-based-sdf-editor.md)
An interactive editor that constructs Signed Distance Fields (SDFs) from primitives and operations using a stack-based interface similar to Reverse Polish Notation (RPN), implicitly representing a tree with postorder traversal. It differs from explicit tree editors by deferring structure resolution until compilation, allowing users to build complex scenes by pushing operations onto a linear stack where only the top item is visible until combined.

### Smooth SDF Boolean Composition
A symbolic representation and evaluation method for constructing complex implicit surfaces by composing primitive SDFs using smooth approximations of Boolean operations [S15, unofficial].
*   **Definition:** Uses smooth AND/OR functions to create rounded fillets between shapes, avoiding sharp creases [S15, unofficial].
*   **Formulas:**
    *   Smooth Intersection (AND): $f_{and} = f_1 + f_2 - \sqrt{f_1^2 + f_2^2}$ [S15, unofficial]
    *   Smooth Union (OR): $f_{or} = f_1 + f_2 + \sqrt{f_1^2 + f_2^2}$ [S15, unofficial]
    *   Subtraction: $f_{sub} = f_{and}(f_1, -f_2)$ [S15, unofficial]
*   **Parameters:** `inside_positive` (Boolean flag indicating if positive values represent the interior) [S15, unofficial].
*   **Usage:** Used to create organic blends between primitives, such as the `smin` function in GLSL shaders [S4, S5, S11, unofficial].

### Patch-wise Merge Loss
A loss term computed within merge cells to ensure the zero-level set of the merged implicit function accurately reproduces the target geometry via Boolean operations [S16].
*   **Definition:** Used in neural implicit surface representations to enforce geometric accuracy during training [S16].
*   **Formula:** $L_{merge}^p = \frac{1}{L} \sum_{l=1}^{L} \frac{1}{J} \sum_{j=1}^{J} L_{merge}^j$, where $L$ is the collection of cells in $S_p$ containing merge cells, and $J$ is the collection of merge cells in $F_{C_l}$ [S16].
*   **Usage:** Applied in differentiable rendering and neural implicit surface reconstruction [S16].

## Operating characteristics
*   **Time Complexity:** For discrete voxel-based implementations (e.g., terrain generation), material index generation and combination is $O(n^3)$, and edge generation is $O(3 \times n^3)$, where $n$ is the resolution [S1]. For ray-marched implementations, the complexity is dominated by the number of marching steps per ray, which depends on the scene's minimum distance and the smoothness of the resulting SDF [G].
*   **Memory Complexity:** Depends on the implementation [G]. Tree-based structures require memory proportional to the number of nodes [G]. Voxel-based structures require $O(n^3)$ for the material grid and edge arrays [S1].
*   **Strengths:** Simple to implement; computationally cheap for ray marching; allows for infinite detail and resolution independence; supports complex hierarchical scene construction [S3, S7, unofficial].
*   **Limitations:** The resulting SDF is only a bound for Intersection and Difference operations, which can cause artifacts in sphere tracing if not handled carefully (e.g., via EPSILON corrections) [S8][S12, unofficial]. Sharp creases from standard Boolean operations can be visually harsh; smooth variants require more complex calculations [S11, S15, unofficial].
*   **When to use:** Ideal for ray-marched rendering of complex geometric scenes composed of primitives [S7, unofficial].
*   **When not to use:** When exact distance bounds are critical for all operations (e.g., in physics simulations requiring precise collision normals) without additional correction steps [S8][S12, unofficial].

## Background
CSG Operations on Implicit Functions originated from the application of Constructive Solid Geometry (CSG) to implicit surfaces [S7, unofficial][S8]. Ricci [1974] established that minimum and maximum operations on functions result in union and intersection operations on their implicit surfaces [S8]. This technique became widely popularized in computer graphics through ray marching and signed distance field rendering, notably by artists and researchers like Iñigo Quilez and Jamie Wong, who demonstrated its efficiency for real-time rendering [S2, S3, S12, unofficial]. It is a fundamental technique in procedural modeling and ray marching shaders [S3, S7, unofficial], and is also applied in modern neural implicit surface representations [S16].

## Sources
[S1] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S2] sungiant/sdf, https://github.com/sungiant/sdf, fetched 2026-10-26 (unofficial)
[S3] Ray Marching and Signed Distance Functions, http://jamie-wong.com/2016/07/15/ray-marching-signed-distance-functions/, fetched 2026-10-26 (unofficial)
[S4] skanderzoghlami/QT-Project-Surfaces-Implicites-Marching-Cube-Sphere-Tracing, https://github.com/skanderzoghlami/QT-Project-Surfaces-Implicites-Marching-Cube-Sphere-Tracing, fetched 2026-10-26 (unofficial)
[S5] arguskern/lumina-graphics-lab, https://github.com/arguskern/lumina-graphics-lab, fetched 2026-10-26 (unofficial)
[S6] Ray Marching and Signed Distance Functions, https://github.com/guevara/read-it-later/issues/4535, fetched 2026-10-26 (unofficial)
[S7] GitHub - narnia-ai-mason/iso-surface-rendering: Robust iso-surface ..., https://github.com/narnia-ai-mason/iso-surface-rendering, fetched 2026-10-26 (unofficial)
[S8] (PDF) Sphere Tracing: A Geometric Method for the Antialiased Ray ..., https://www.researchgate.net/publication/2792108_Sphere_Tracing_A_Geometric_Method_for_the_Antialiased_Ray_Tracing_of_Implicit_Surfaces, fetched 2026-10-27
[S9] markpmlim/RaymarchingAndSDF, https://github.com/markpmlim/RaymarchingAndSDF, fetched 2026-10-27 (unofficial)
[S10] JamesRicher/TerminalSignedDistanceFieldRenderer, https://github.com/JamesRicher/TerminalSignedDistanceFieldRenderer, fetched 2026-10-27 (unofficial)
[S11] PDF COS 426 Final Project Writeup Raymarching with Signed Distance Fields, https://jbaum98.github.io/cos426_final_project/writeup.pdf, fetched 2026-10-27 (unofficial)
[S12] Ray Marching and Signed Distance Functions — GLSL in the..., https://www.mysimulator.uk/content/articles/ray-marching-sdf.html, fetched 2026-10-29 (unofficial)
[S13] Ray Marching and Signed Distance Functions: Sphere Tracing..., https://www.mysimulator.uk/articles/ray-marching/, fetched 2026-10-29 (unofficial)
[S14] http://www.oocities.org/tzukkers/isosurf/isosurfaces.html, fetched 2026-10-30 (unofficial)
[S15] RomanKotov/isosurface-extraction-comparison, https://github.com/RomanKotov/isosurface-extraction-comparison, fetched 2026-10-27 (unofficial)
[S16] Patch-Grid: An Efficient and Feature-Preserving Neural Implicit Surface Representation, https://doi.org/10.1145/3727142, fetched 2026-10-28
