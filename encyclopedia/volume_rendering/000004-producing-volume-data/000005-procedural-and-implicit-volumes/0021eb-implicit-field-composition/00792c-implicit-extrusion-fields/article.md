# Implicit Extrusion Fields

Also called: 2D Potential Field Extrusion, Extrusion of free-form curves, Implicit Space Extrusion, Profile Extrusion, Profile extrusion in implicit space

## Overview
Implicit Extrusion Fields generate 3D volume objects by extruding a 2D free-form profile $G(X, Y) = 0$ along trajectories defined by the intersections of iso-potential surfaces of two 3D potential functions $f_1$ and $f_2$ [S1]. Unlike traditional Boolean composition which blends primitives globally, this method unifies modeling, sculpture, and composition into a single metaphor: the user defines the extrusion trajectories via $f_1, f_2$ and the cross-sectional shape via $G$ [S1]. It sets itself apart from [Implicit Surface Primitives](1800-implicit-surface-primitives.md) by allowing arbitrary free-form profiles rather than just primitive shapes, and from [Signed Distance Function (SDF) Generation and Processing](5342-signed-distance-function-sdf-generation-and-processing.md) by operating on general potential fields rather than strictly distance-based fields, enabling complex blending and sculpting [S1].

## How it works
**Inputs:**
1. Two 3D potential fields $f_1: \mathbb{E}^3 \rightarrow \mathbb{R}$ and $f_2: \mathbb{E}^3 \rightarrow \mathbb{R}$ [S1].
2. A 2D implicit profile function $G: \mathbb{I}^2 \rightarrow \mathbb{I}$, where $\mathbb{I}^2$ is the implicit space defined by $f_1$ and $f_2$ [S1].

**Outputs:**
A 3D potential field $f_3: \mathbb{E}^3 \rightarrow \mathbb{R}$ representing the volume object, where the surface is the zero iso-potential $f_3(p) = 0$ [S1].

**Data Structures:**
*   **Implicit Space $\mathbb{I}^2$:** A coordinate system where each axis corresponds to a potential field value [S1].
*   **Euclidean Space $\mathbb{E}^3$:** Standard 3D space with coordinates $(x, y, z)$ [S1].
*   **Grid:** A regular 3D grid stores the potential field values. Typical implementation uses a $128^3$ voxel grid [S1].
*   **Visualization Window:** Displays a 2D plane section of the potential values [S1]. Colors identify regions based on the signs of $f_1$ and $f_2$:
    *   Red: $f_1 \le 0$ and $f_2 \ge 0$
    *   Green: $f_1 \ge 0$ and $f_2 \le 0$
    *   Purple: $f_1 < 0$ and $f_2 < 0$
    *   Bright Gray: $f_1 > 0$ and $f_2 > 0$ [S1]

**Steps:**
1.  **Define Potential Fields:** Select two linearly independent potential functions $f_1$ and $f_2$ mapping $\mathbb{E}^3$ to $\mathbb{R}$ [S1]. These define the "implicit space" and the extrusion trajectories [S1].
2.  **Define Profile:** Define a 2D function $G(X, Y)$ in the implicit space $\mathbb{I}^2$ [S1]. The profile is the curve $G(X, Y) = 0$ [S1].
    *   *Note:* To ensure intuitive control, $G$ should be defined as a free-form implicit curve rather than a single-valued function $Y=H(X)$, which restricts vertical lines (e.g., $X=0$) and user freedom [S1].
3.  **Compose Fields:** Compute the resulting field $f_3$ by composing $G$ with $f_1$ and $f_2$:
    $$ f_3(x, y, z) = G(f_1(x, y, z), f_2(x, y, z)) $$ [S1]
4.  **Extract Surface:** The 3D surface is the set of points $p \in \mathbb{E}^3$ such that $f_3(p) = 0$ [S1].

**Formulas:**
The core composition is defined as [S1]:
$$ G : \mathbb{I}^2 \rightarrow \mathbb{I} $$
$$ (X, Y) \rightarrow Z = G(X, Y) $$
$$ \text{or } (f_1, f_2) \rightarrow f_3 = G(f_1, f_2) $$
where $f_i : \mathbb{R}^3 \rightarrow \mathbb{R}$ for $i=1,2$ [S1].

For the specific union operator with smooth transitions, the source defines $H$ using one-dimensional cubic polynomial splines [S1]:
$$ G(f_1, f_2) = \min(f_1, f_2) - H(|f_1 - f_2|) $$ [S1]

**Parameters:**
*   **Grid Resolution:** $128^3$ voxels is used in the cited examples [S1].
*   **Profile Control:** Control points for $G$ can be selected directly in $\mathbb{E}^3$ to restore intuitive control [S1]. To exactly follow the zero iso-potential surface of $f_1$ or $f_2$, the corresponding coordinate (abscissa for $f_1$, ordinate for $f_2$) of the profile control points must be explicitly fixed to zero [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def create_grid(size):
    """Initialize a 3D grid of zeros."""
    return [[[0.0] * size for _ in range(size)] for _ in range(size)]

def create_2d_image(width, height):
    """Initialize a 2D image array."""
    return [[None] * width for _ in range(height)]

def implicit_extrusion_field(f1, f2, G, grid_resolution):
    """
    Computes the implicit extrusion field f3 = G(f1, f2).
    
    Args:
        f1: Function mapping (x, y, z) -> float. 3D potential field 1.
        f2: Function mapping (x, y, z) -> float. 3D potential field 2.
        G: Function mapping (X, Y) -> float. 2D profile function in implicit space.
        grid_resolution: Integer. Size of the cubic grid (e.g., 128).
        
    Returns:
        grid: 3D list of lists of lists containing the potential values of f3.
    """
    grid = create_grid(grid_resolution)
    for x in range(grid_resolution):
        for y in range(grid_resolution):
            for z in range(grid_resolution):
                val_f1 = f1(x, y, z)
                val_f2 = f2(x, y, z)
                grid[x][y][z] = G(val_f1, val_f2)
    return grid

def visualize_profile_section(f1, f2, grid, slice_axis, slice_index):
    """
    Visualizes a plane section of the potential values to aid profile design.
    
    Args:
        f1: Function mapping (x, y, z) -> float.
        f2: Function mapping (x, y, z) -> float.
        grid: 3D list of lists of lists of potential values.
        slice_axis: Integer. Axis to slice along (0, 1, or 2).
        slice_index: Integer. Index along the slice axis.
        
    Returns:
        image: 2D list where each pixel is colored based on signs of f1 and f2.
    """
    size = len(grid)
    image = create_2d_image(size, size)
    RED = (255, 0, 0)
    GREEN = (0, 255, 0)
    PURPLE = (128, 0, 128)
    BRIGHT_GRAY = (200, 200, 200)
    BLACK = (0, 0, 0)

    for u in range(size):
        for v in range(size):
            if slice_axis == 0:
                val_f1 = f1(u, v, slice_index)
                val_f2 = f2(u, v, slice_index)
            elif slice_axis == 1:
                val_f1 = f1(slice_index, v, u)
                val_f2 = f2(slice_index, v, u)
            else:
                val_f1 = f1(u, v, slice_index)
                val_f2 = f2(u, v, slice_index)

            if val_f1 <= 0 and val_f2 >= 0:
                color = RED
            elif val_f1 >= 0 and val_f2 <= 0:
                color = GREEN
            elif val_f1 < 0 and val_f2 < 0:
                color = PURPLE
            elif val_f1 > 0 and val_f2 > 0:
                color = BRIGHT_GRAY
            else:
                color = BLACK
            image[u][v] = color
    return image
```

**Edge Cases and Pitfalls:**
*   **Non-Point Mapping:** A point $P(X, Y)$ in $\mathbb{I}^2$ represents a curve in $\mathbb{E}^3$ (the intersection of $f_1=X$ and $f_2=Y$), not a single point. The profile $G=0$ becomes a surface formed by the continuous succession of these curves [S1].
*   **Intuitiveness:** When profiles are complicated, the link between the profile shape in $\mathbb{I}^2$ and the resulting object shape in $\mathbb{E}^3$ becomes less intuitive [S1].
*   **Single-Valued Limitation:** Defining $G$ as $Y=H(X)$ prevents defining vertical lines (e.g., $X=0$) and limits user freedom [S1].
*   **Precision:** To exactly follow the zero iso-potential of $f_1$ or $f_2$, control points must have their corresponding coordinate fixed to zero [S1].

## Subtopics

### Implicit Field Composition
Combines terrain (fractal noise), a cube, and a sphere into a single implicit field using max/min operations. [Implicit Field Composition](2652-implicit-field-composition.md)

### Implicit Surface Primitives
Basic geometric shapes (spheres, cylinders, etc.) defined by potential functions. [Implicit Surface Primitives](1800-implicit-surface-primitives.md)

### Signed Distance Function (SDF) Generation and Processing
Methods for creating and manipulating SDFs, which are a specific type of potential field. [Signed Distance Function (SDF) Generation and Processing](5342-signed-distance-function-sdf-generation-and-processing.md)

## Operating characteristics
*   **Time Complexity:** The computation time for the composition operator itself depends on the complexity of $G$ [S1]. Using free-form profiles with smooth transitions increases evaluation time by an average factor of $\simeq 3.1$ compared to sharp R-function operators [S1].
*   **Memory Complexity:** Requires storing the potential field in a regular grid [S1].
*   **Measured Performance:**
    *   **Visualization:** Fast volume rendering (ray-casting or hardware rendering) takes about 1 second on a $128^3$ grid [S1].
    *   **Extraction:** Marching cubes extraction takes 5–10 seconds on an 866 MHz AMD Athlon processor, depending on object complexity [S1].
    *   **Design Time:** Average of 1.5 hours to design one complex object built with a few primitives [S1].
*   **Strengths:** Unifies composition, sculpture, and primitive creation into a single metaphor; allows free-form profiles; enables accurate control by selecting profile points directly in $\mathbb{E}^3$ [S1].
*   **Limitations:** Computationally more expensive than simple Boolean operators; less intuitive for complex profiles; requires grid-based storage [S1].
*   **When to Use:** When free-form sculpting along specific trajectories defined by potential fields is required, or when blending primitives with smooth, custom transitions [S1].
*   **When Not to Use:** When hardware acceleration is unavailable for large grids, or when simple primitive Boolean operations suffice [S1].

## Background
Implicit Extrusion Fields were introduced by Barthe et al. [S1]. The concept builds on the notion of "implicit spaces" where coordinates are potential fields [S1]. The method was developed to provide accurate and intuitive manipulation of implicit objects, addressing the limitations of earlier methods that used single-valued functions for profiles, which restricted user freedom and intuitive control [S1]. It is used in modeling interfaces where volumes are stored in regular grids and visualized with ray-casting rendering using triquadratic reconstruction [S1].

## Sources
[S1] Two-dimensional Potential Fields for Advanced Implicit Modeling Operators, https://doi.org/10.1111/1467-8659.t01-1-00643, fetched 2026-10-26
