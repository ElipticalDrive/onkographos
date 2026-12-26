# Hyperstreamlines

Also called: Helix hyperstreamlines, Hyperstreamsurfaces, Tensor Streamlines, Tube hyperstreamlines

## Overview
Hyperstreamlines are a continuous visualization technique for tensor fields that replaces discretely spaced glyphs to improve perception and reduce cluttering [S4, unofficial]. The trajectory follows a streamline of one of the eigenvector fields, typically the major eigenvector, while the other two eigenvectors and their corresponding eigenvalues define the directions and lengths of the ellipsoidal cross-section [S4, unofficial]. This extends streamtubes by scaling the cross sections with the transverse diffusivities or stresses rather than using a constant radius [S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D tensor field $T(\mathbf{x})$ [S1][S3, unofficial].
*   **Output:** A set of geometric primitives (tubes or helices) representing the hyperstreamlines [S1][S3, unofficial].

**Data Structures:**
*   **Tensor Field:** A grid where each cell contains a $3 \times 3$ symmetric matrix [S1][S3, unofficial].
*   **Eigen-decomposition:** For each point $\mathbf{x}$, compute eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$ and corresponding orthonormal eigenvectors $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$ [S1][S3, unofficial].
*   **Primitive:** A geometric shape (ellipse or cross) defined in the local frame of the streamline [S3, unofficial].

**Steps:**
1.  **Select Longitudinal Eigenvector:** Choose one of the three eigenfields (major, medium, or minor) to define the longitudinal direction of the hyperstreamline [S2, unofficial].
2.  **Integrate Streamline:** Compute the streamline curve $\mathbf{r}(t)$ by integrating the selected eigenvector field $\mathbf{v}_{long}$ along the tensor field [S3, unofficial].
3.  **Define Cross-Section:** At each point $\mathbf{r}(t)$ along the streamline, the remaining two eigenvectors $\mathbf{v}_{trans1}$ and $\mathbf{v}_{trans2}$ define the orientation of the cross-section [S1][S4, unofficial].
4.  **Sweep Primitive:** Sweep a geometric primitive along the streamline [S3, unofficial].
    *   **Ellipse:** The major and minor axes of the ellipse are aligned with $\mathbf{v}_{trans1}$ and $\mathbf{v}_{trans2}$ [S3, unofficial]. Sweeping the ellipse results in a tubular shape [S3, unofficial].
    *   **Cross:** Two line segments intersecting at the streamline center, aligned with $\mathbf{v}_{trans1}$ and $\mathbf{v}_{trans2}$ [S3, unofficial]. Sweeping the cross results in a helical shape if the cross arms rotate in some tensor fields [S3, unofficial].
5.  **Coloring:** Color the hyperstreamline using either the eigenvalue corresponding to the eigenvector defining its trajectory, or other scalar quantities [S4, unofficial]. For stress fields, color can present magnitudes of principal stresses, e.g., blue for high values and red for low values [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_hyperstreamline(tensor_field, start_point, primitive_type='ellipse', domain_bounds=None):
    """
    Computes a single hyperstreamline.
    tensor_field: Function T(x) returning 3x3 matrix.
    start_point: Initial 3D vector.
    primitive_type: 'ellipse' or 'cross'.
    domain_bounds: Tuple of (min_coords, max_coords) for the simulation domain.
    """
    current_pos = start_point
    path_points = []
    dt = 0.01
    max_steps = 1000
    
    for i in range(max_steps):
        T = tensor_field(current_pos)
        # Standard linear algebra routine for 3x3 symmetric eigen-decomposition
        eigenvalues, eigenvectors = standard_eigen_decompose(T)
        
        v_long = eigenvectors[:, 0]
        v_trans1 = eigenvectors[:, 1]
        v_trans2 = eigenvectors[:, 2]
        
        cross_section = {
            'position': current_pos,
            'v_long': v_long,
            'v_trans1': v_trans1,
            'v_trans2': v_trans2,
            'lambda1': eigenvalues[0],
            'lambda2': eigenvalues[1],
            'lambda3': eigenvalues[2]
        }
        path_points.append(cross_section)
        
        current_pos = current_pos + dt * v_long
        
        if domain_bounds is not None and not is_in_domain(current_pos, domain_bounds):
            break
            
    return path_points

def render_cross_section(cross_section, primitive_type):
    """
    Generates geometry for the cross-section at a specific point.
    """
    v1 = cross_section['v_trans1']
    v2 = cross_section['v_trans2']
    l1 = cross_section['lambda2']
    l2 = cross_section['lambda3']
    
    if primitive_type == 'ellipse':
        axis_a = l1
        axis_b = l2
        return create_ellipse(center=cross_section['position'], axis1=v1 * axis_a, axis2=v2 * axis_b)
    elif primitive_type == 'cross':
        arm_len = l1
        arm1 = v1 * arm_len
        arm2 = v2 * arm_len
        return create_cross(center=cross_section['position'], arm1=arm1, arm2=arm2)

def standard_eigen_decompose(M):
    # Standard linear algebra routine for 3x3 symmetric eigen-decomposition
    pass

def is_in_domain(point, bounds):
    # Standard boundary check
    return all(bounds[0][i] <= point[i] <= bounds[1][i] for i in range(3))

def create_ellipse(center, axis1, axis2):
    # Standard geometric primitive generation
    pass

def create_cross(center, arm1, arm2):
    # Standard geometric primitive generation
    pass
```

**Edge Cases and Pitfalls:**
*   **Isotropic Regions:** In regions where eigenvalues are nearly equal, eigenvectors become unstable due to noise and partial voluming effects, leading to ambiguous orientations [S2, unofficial].
*   **Critical Points:**
    *   **Locus:** Points where the longitudinal eigenvector vanishes [S3, unofficial].
    *   **Surface:** Points where the cross-section becomes singular (reduced to a line or point) [S3, unofficial].
*   **Sign Changes and Degeneracy:** If one of the principal stresses changes sign, the tube hyperstreamline ceases to exist and the ellipsoid converts to a paraboloid [S1]. Before that, if one of the two other principal stresses becomes zero, the tube degenerates [S1]. Negative values for one or both transverse principal stresses make the tube visualization unusable [S1].
*   **Helical Artifacts:** When using the cross primitive, the transverse eigenvectors may rotate along the streamline, causing the arms to twist and form a helical shape [S3, unofficial].

## Subtopics

### Tensorlines
A variation that stabilizes the propagation direction by considering the input velocity vector, output velocity vector, and major eigenvector, with component weighting depending on anisotropy [S2, unofficial].

### Streamtubes
Used in linear anisotropic regions, representing a simpler tubular shape without explicit cross-sectional encoding of transverse eigenvectors [S2, unofficial].

### Streamsurfaces
Used in planar anisotropic surfaces, representing a 2D manifold of flow rather than a 1D line with a cross-section [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides a continuous representation of a tensor field, replacing discretely spaced glyphs to improve perception and reduce cluttering [S4, unofficial].
*   **Limitations:** Sensitive to noise in isotropic regions; visual clutter in dense fields; tube visualization becomes unusable with negative transverse principal stresses [S1][S2, unofficial].
*   **When to use:** When the primary interest is the direction of maximum diffusion/stress and the local anisotropy structure [S1][S3, unofficial].
*   **When not to use:** In highly isotropic regions where eigenvectors are unstable; when transverse principal stresses become negative or zero [S1][S2, unofficial].

## Background
Hyperstreamlines were introduced by Delmarcelle and Hesselink as an extension of streamlines to tensor fields [S1][S2, unofficial]. They are widely used in the visualization of diffusion tensor MRI (DT-MRI) data to visualize neural pathways, where the major eigenvector defines the trajectory [S3, unofficial]. The technique addresses the limitations of scalar or vector-only visualizations by incorporating the full tensor information into the geometry of the visualization primitive [S4, unofficial].

## Sources
[S1] Tensor visualizations in computational geomechanics, https://doi.org/10.1002/nag.223, fetched 2026-10-27
[S2] PDF Tensor Field Visualization - ETH Z, https://cgl.ethz.ch/teaching/scivis_common/stuff/StuttgartCourse/VIS-Modules-08-Tensor_Field_Visualization.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF Tensor Visualization, http://www.csc.lsu.edu/~karki/courses/SV/19-TensorVis.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF 716Handout7_TensorIcons - Auckland, https://www.cs.auckland.ac.nz/courses/compsci716s2t/lectures/716Handout7_TensorIcons_1up.pdf, fetched 2026-10-28 (unofficial)
