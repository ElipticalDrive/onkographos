# Derived Field Computation

Also called: Derived Fields, Field Composition via Functions, Recursive Field Generators

## Overview
Derived Field Computation constructs new data fields by applying mathematical functions to base simulation fields or other previously computed derived fields [S1]. It solves the problem of accessing complex, non-native physical quantities (such as velocity magnitude or angular momentum) without requiring the underlying simulation code to pre-calculate them, enabling on-the-fly analysis and visualization [S1]. Unlike sibling methods that focus on specific visual scalarizations like helicity or metric fields, this method provides the general computational framework for generating arbitrary point-wise or object-level quantities from raw multi-component data [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Base fields (e.g., velocity components $v_x, v_y, v_z$, density, temperature) and/or other derived fields [S1].
*   **Output:** A new field array (e.g., NumPy array) containing the computed values at each cell or particle location [S1].

**Data Structures:**
*   **Field Container:** A global registry storing field definitions, metadata (units, projection rules), and dependencies [S1].
*   **Data Object:** A structure providing access to base fields [S1]. For 3D grid data, it may include **buffer cells** from neighboring grids to support finite difference stencils that extend beyond a single grid patch [S1].
*   **Object Quantities:** For region-based calculations, data is accessed via containers (e.g., spheres) that define spatial regions [S1].

**Steps:**
1.  **Definition:** Define a function that operates on the input data structure [S1]. The function must accept a `field` object and a `data` dictionary/array [S1].
2.  **Registration:** Add the function to the global field container, specifying metadata such as units and required input fields [S1].
3.  **Evaluation:** When the derived field is requested, the system selects appropriate grid patches [S1]. It masks out regions where higher-resolution data is available if applicable [S1]. It retrieves base field values, including buffer cells if needed [S1]. It executes the user-defined function using array operations (e.g., NumPy) [S1].
4.  **Caching/Recursion:** If the derived field depends on other derived fields, those dependencies are evaluated first [S1].

**Formulas:**
*   **Point-wise Magnitude:** For a velocity vector $\mathbf{v} = (v_x, v_y, v_z)$, the magnitude $V$ is:
    $$ V = \sqrt{v_x^2 + v_y^2 + v_z^2} $$
    [S1]

**Parameters:**
*   **Buffer Cells:** The number of neighboring cells to include from adjacent grids [S1]. This is specified when requesting 3D data to enable higher-order methods like finite differences [S1]. A default value is not given in the sources [G].

**Pitfalls:**
*   **Boundary Conditions:** Finite difference stencils may extend beyond the computational domain of a single grid patch [S1]. This is handled by utilizing covering grids to provide buffer cells from neighboring grids [S1].
*   **Precision:** Standard floating-point operations are used; no specific precision constraints are noted beyond standard array operations [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def VelocityMagnitude(field, data):
    """
    Computes the magnitude of the velocity vector from base velocity fields.
    
    Args:
        field: The field object (metadata).
        data: Dictionary containing base fields, e.g., data["x-velocity"].
        
    Returns:
        numpy.ndarray: The magnitude of velocity at each cell.
    """
    vx = data["x-velocity"]
    vy = data["y-velocity"]
    vz = data["z-velocity"]
    
    # Compute magnitude using element-wise operations
    magnitude = np.sqrt(vx**2.0 + vy**2.0 + vz**2.0)
    return magnitude

def RegisterDerivedFields(field_container):
    """
    Registers derived fields into the global container.
    """
    # Add velocity magnitude to the container
    # Metadata (units, dependencies) would be specified here in a real implementation
    field_container.add_field("VelocityMagnitude", function=VelocityMagnitude)

# Example usage:
# data_obj = get_data_object(...)
# vel_mag = data_obj["VelocityMagnitude"]
```

## Subtopics

### [Vector Field Generation from Image](19568-vector-field-generation-from-image.md)
This method synthesizes a 2D vector field from a scalar input image to enable visualization techniques such as Line Integral Convolution (LIC). It derives flow directionality by computing the gradient of a smoothed image and rotating the resulting vectors by 90 degrees. It builds on Derived Field Computation and operates alongside Scalar Field Functions [G].

### [Scalar Field Functions](23563-scalar-field-functions.md)
Scalar Field Functions are analytical mathematical functions used to generate synthetic scalar fields for testing and validating gradient reconstruction accuracy in volume rendering. They provide a known ground truth gradient, allowing for precise error measurement against reconstructed gradients. They are distinguished from data-driven methods by their deterministic, closed-form nature, which allows for controlled variation of spatial frequency and complexity [G].

### Object Quantities
Derived quantities constructed from whole regions of space (e.g., total mass, angular momentum vector, center of mass) [S1]. They are defined by relationships of points contained within a data container [S1].
*   **Steps:** Defined in two stages: 1) Calculation stage: intermediate values are created and stored. 2) Reduction stage: intermediate values are combined to produce a final result [S1]. This allows transparent parallelization [S1].
*   **Code:** `L_vec = sphere.quantities["AngularMomentumVector"]()` [S1].
*   **Comparison:** Unlike point-wise fields, object quantities operate on the entire set of points in a container, enabling bulk manipulations and parallel reduction of large datasets [S1].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of cells/particles in the region of interest, as operations are typically element-wise array computations [S1].
*   **Memory Complexity:** Proportional to the size of the output field plus any temporary buffers for intermediate calculations (e.g., gradients) [S1].
*   **Performance:** Generating derived fields is described as "straightforward and fast" when using optimized array operations (e.g., NumPy) [S1].
*   **Strengths:** Flexibility to define arbitrary quantities; automatic handling of dependencies; transparent parallelization for object quantities [S1].
*   **Limitations:** Requires careful handling of grid boundaries and buffer cells for derivative-based fields [S1].
*   **When to use:** When the required physical quantity is not directly stored in the simulation output but can be derived from base fields [S1].

## Background
Derived Field Computation is a core feature of the **yt** analysis toolkit, a multi-code analysis framework for astrophysical simulation data [S1]. It was introduced to allow users to define custom fields based on simulation output or other derived fields, facilitating complex analysis without modifying the underlying simulation codes [S1]. The system supports both point-wise field definitions and region-based object quantities, with the latter designed for transparent parallel execution [S1].

## Sources
[S1] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
