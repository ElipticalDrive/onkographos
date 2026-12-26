# Stream Lines

Also called: Integral Curve, Streamline Visualization, Streamlines on Isosurface, Surface Streamline Generation

## Overview
Stream lines are a visualization method for vector fields that trace the trajectories of massless particles, solving the problem of revealing flow direction and structure in continuous data [S1, S3, S4, S9, unofficial]. Unlike static glyphs which only show local orientation, stream lines trace continuous trajectories through the field [S4, S8, unofficial]. They are distinct from path lines (time-varying particle tracks) and streak lines (continuous release from a point) by being tangential to the flow field at a specific instant in time, assuming steady-state conditions [S4, S8, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A vector field $\mathbf{v}(\mathbf{x})$ (typically steady), a set of seed points $\mathbf{x}_0$, and integration parameters (step size $\Delta t$, maximum steps/length). [S1, S3, S9, unofficial]
*   **Output:** A set of polylines (sequences of vertices) representing the trajectories. [S2][S9, unofficial]

**Data Structures:**
*   **Vector Field:** Stored as a 3D grid. In GPU implementations, bound as a 3D texture (`cudaTextureType3D`) with linear filtering and clamp addressing for trilinear interpolation. [S13, unofficial]
*   **Seeds:** An array of 3D coordinates (`float3`). [S9, S13, unofficial]
*   **Output Buffers:**
    *   `outVertices`: Array of `float3` positions. Each streamline occupies `maxSteps / geometrySampling + 1` vertices. [S9, S13, unofficial]
    *   `outVertexColors`: Array of `float3` colors, mapped from vector magnitude. [S9, S13, unofficial]
    *   `outComputedSteps`: Array of `uint` tracking the number of steps per streamline. [S9, S13, unofficial]

**Numbered Steps:**

1.  **Seeding:** Initialize particle positions $\mathbf{x}_0$ at specified seed locations (e.g., uniform grid, line source, or point cloud). [S1, S3, S9, unofficial]
2.  **Initialization:** Set current position $\mathbf{x} = \mathbf{x}_0$. Store $\mathbf{x}$ in the output vertex buffer. [G]
3.  **Integration Loop:** For each step $i$ from 1 to `maxSteps`:
    a.  **Boundary Check:** If $\mathbf{x}$ is outside the volume bounds (e.g., $x < 0$ or $x > \text{width}$), terminate the streamline. [S9, S13, unofficial]
    b.  **Vector Sampling:** Evaluate $\mathbf{v}(\mathbf{x})$ using trilinear interpolation from the discrete grid data. [S1, S7, S9, unofficial]
    c.  **Termination Check:** If $|\mathbf{v}(\mathbf{x})|$ is below a threshold, terminate. [S1, S7, unofficial]
    d.  **Position Update:** Compute the next position $\mathbf{x}_{new}$ using an integrator (Euler or Runge-Kutta). [S1, S9, S13, unofficial]
    e.  **Storage:** If `geometrySampling` dictates, write $\mathbf{x}_{new}$ to `outVertices` and the corresponding magnitude-derived color to `outVertexColors`. [S9, S13, unofficial]
    f.  **Advance:** Set $\mathbf{x} = \mathbf{x}_{new}$. [S9, S13, unofficial]
4.  **Rendering:** Render the output vertices as line strips or tubes. [S2][S9, unofficial]

**Formulas:**

The fundamental ODE for a streamline in a steady field is:
$$ \frac{d\mathbf{r}}{dt} = \mathbf{v}(\mathbf{r}(t)) $$
with initial condition $\mathbf{r}(t_0) = \mathbf{x}_0$. [S1, S4, unofficial]

**Interpolation:**
Vector components $\mathbf{v} = (v_x, v_y, v_z)$ at position $\mathbf{x}=(x,y,z)$ are obtained via piecewise trilinear interpolation of the grid nodes. [S7, unofficial] For a cell defined by corners $(x_i, y_i, z_i)$ to $(x_i+dx, y_i+dy, z_i+dz)$, the weights $b_1 \dots b_8$ are:
$$ b_1 = \frac{(x_i+dx-x)(y_i+dy-y)(z_i+dz-z)}{dx \cdot dy \cdot dz} $$
$$ b_2 = \frac{(x-x_i)(y_i+dy-y)(z_i+dz-z)}{dx \cdot dy \cdot dz} $$
$$ b_3 = \frac{(x-x_i)(y-y_i)(z_i+dz-z)}{dx \cdot dy \cdot dz} $$
$$ b_4 = \frac{(x_i+dx-x)(y_i+dy-y)(z-z_i)}{dx \cdot dy \cdot dz} $$
$$ b_5 = \frac{(x_i+dx-x)(y_i+dy-y)(z-z_i)}{dx \cdot dy \cdot dz} $$
$$ b_6 = \frac{(x-x_i)(y_i+dy-y)(z-z_i)}{dx \cdot dy \cdot dz} $$
$$ b_7 = \frac{(x-x_i)(y-y_i)(z-z_i)}{dx \cdot dy \cdot dz} $$
$$ b_8 = \frac{(x_i+dx-x)(y_i+dy-y)(z-z_i)}{dx \cdot dy \cdot dz} $$
The vector components are computed by combining the grid node values with these weights. [S7, unofficial]

**Integrators:**

*   **Euler Method (1st Order):**
    $$ \mathbf{r}(t + \Delta t) = \mathbf{r}(t) + \Delta t \cdot \mathbf{v}(\mathbf{r}(t)) $$
    Simple but less accurate. Used for time-averaged fields. [S1, unofficial]

*   **Runge-Kutta 4 (RK4):**
    $$ \mathbf{r}_{new} = \mathbf{r} + \frac{\Delta t}{6} (k_1 + 2k_2 + 2k_3 + k_4) $$
    Where:
    $$ k_1 = \mathbf{v}(\mathbf{r}) $$
    $$ k_2 = \mathbf{v}(\mathbf{r} + \frac{\Delta t}{2} k_1) $$
    $$ k_3 = \mathbf{v}(\mathbf{r} + \frac{\Delta t}{2} k_2) $$
    $$ k_4 = \mathbf{v}(\mathbf{r} + \Delta t k_3) $$
    Requires 4 texture lookups per step. [S5][S9, S13, unofficial]

*   **Higher Order (6th Order RK):**
    Used in some real-time VR implementations for enhanced precision. [S14]

**Parameters:**
*   **$\Delta t$ (Step Size):** Typically chosen to match the minimum voxel dimension (e.g., 0.5–1 mm) to balance precision and performance. [S1, unofficial]
*   **`maxSteps` / `MaximumStreamlineLength`:** Limits the integration distance. Typical value: $6\pi$ units or a fixed number of steps. [S3, unofficial]
*   **`geometrySampling`:** Integer specifying how many integration steps occur between each output vertex. E.g., if 2, every second computed point is stored. Allows high-precision integration (small $\Delta t$) while reducing GPU memory usage for the output geometry. [S9, S13, unofficial]
*   **Seed Geometry:** Can be a Point Cloud (defined by center, radius, count) or a Line Source (defined by endpoints and resolution). [S3, unofficial]

**Pseudocode (CUDA-style Kernel):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_streamline(seed_pos, volume_size, vector_field, magnitude_ctf, 
                       dt, max_steps, geometry_sampling, threshold):
    out_vertices = []
    out_colors = []
    
    # Use double precision for integration accuracy [S9, S13, unofficial]
    pos = [float(seed_pos[0]), float(seed_pos[1]), float(seed_pos[2])]
    
    # Store initial point [G]
    out_vertices.append(pos[:])
    
    geometry_step = geometry_sampling
    
    for step in range(1, max_steps + 1):
        # Boundary check [S9, S13, unofficial]
        if (pos[0] < 0 or pos[1] < 0 or pos[2] < 0 or 
            pos[0] > volume_size[0] or pos[1] > volume_size[1] or pos[2] > volume_size[2]):
            break
            
        # Sample vector field via trilinear interpolation [S7, unofficial]
        v = trilinear_interpolate(vector_field, pos)
        
        # Termination check: magnitude threshold [S1, S7, unofficial]
        if (v[0]**2 + v[1]**2 + v[2]**2)**0.5 < threshold:
            break
            
        # Integration (RK4) [S5][S13, unofficial]
        k1 = trilinear_interpolate(vector_field, pos)
        k2 = trilinear_interpolate(vector_field, [pos[0]+0.5*dt*k1[0], pos[1]+0.5*dt*k1[1], pos[2]+0.5*dt*k1[2]])
        k3 = trilinear_interpolate(vector_field, [pos[0]+0.5*dt*k2[0], pos[1]+0.5*dt*k2[1], pos[2]+0.5*dt*k2[2]])
        k4 = trilinear_interpolate(vector_field, [pos[0]+dt*k3[0], pos[1]+dt*k3[1], pos[2]+dt*k3[2]])
        dv = [
            (k1[0] + 2*k2[0] + 2*k3[0] + k4[0]) * dt / 6,
            (k1[1] + 2*k2[1] + 2*k3[1] + k4[1]) * dt / 6,
            (k1[2] + 2*k2[2] + 2*k3[2] + k4[2]) * dt / 6
        ]
        
        # Update position [S9, S13, unofficial]
        pos[0] += dv[0]
        pos[1] += dv[1]
        pos[2] += dv[2]
        
        # Geometry sampling: only store every Nth point [S9, S13, unofficial]
        geometry_step -= 1
        if geometry_step == 0:
            geometry_step = geometry_sampling
            
            # Store vertex
            out_vertices.append(pos[:])
            
            # Map magnitude to color [S13, unofficial]
            mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
            color = lookup_color_transfer_function(mag, magnitude_ctf)
            out_colors.append(color)
            
    return out_vertices, out_colors

def trilinear_interpolate(field, pos):
    # Standard trilinear interpolation of grid nodes [G]
    pass

def lookup_color_transfer_function(mag, ctf):
    # Maps scalar magnitude to RGB color using a 1D transfer function [G]
    pass
```

## Subtopics

### [Adaptive Stream Line Seeding](5604-adaptive-stream-line-seeding.md)
Dynamically increases streamline density in diverging regions (turbulence/vortices) by subdividing neighboring lines that exceed a distance threshold.

### [Directional Textured Tracelines](6965-directional-textured-tracelines.md)
Enhances 1D lines with animated 1D textures (e.g., zebra patterns) to explicitly convey flow direction, solving the ambiguity of static lines.

### [Stream Surfaces](7696-stream-surfaces.md)
Stitches adjacent streamlines to form surfaces, providing topological separation of the flow domain, distinct from discrete curves.

### [Higher Order Tensor (HOT) Lines](14000-higher-order-tensor-hot-lines.md)
Tracks lines following local maxima of higher-order tensor spherical functions, allowing visualization of fiber crossings that second-order tensor lines cannot represent.

### [Speedlines](17581-speedlines.md)
Illustrative technique using cones along receding bounding contours of moving features to indicate motion history, distinct from continuous field integration.

### Flow Geometry Bricks Rendering
A rendering approach for flow visualization (arrows and streamlines) using geometry bricks that hold range information of the visible region, constructed for the whole visible horseshoe region only when needed. [S6, unofficial] Streamlines are stored in a single vertex buffer as a line strip, and arrows in an indexed vertex buffer. [S6, unofficial] All geometry is rendered as opaque before the semi-transparent volume with back-to-front blending, using depth testing to mix geometry and volume accurately. [S6, unofficial]

### Parametric Line Streamlines
A method using the direction of parametric lines to orientate streamlines. [S16]

### Tensorlines
A stabilization technique for tensor field visualization that uses a weighted combination of input velocity, output velocity (after tensor operation), and the major eigenvector to define the advection vector. [S17, unofficial] For linear anisotropy, weight is only on the major eigenvector; otherwise, weights are distributed. [S17, unofficial] This stabilizes propagation in isotropic regions where Hyperstreamlines suffer from ambiguity. [S17, unofficial]

### Streakline Visualization
Visualizing a static vector field at an instant in time by simulating the path of particles ('balls and streamers') released into the flow. [S11] Often referred to as 'particle advection'. [S11] Like streamlines, it requires interpolation and a vector field with positions, data, and connections. [S11]

## Operating characteristics
*   **Measured Performance:** On a 640x640x640 grid (4-byte float), processing time for streamlines was 10 seconds per image. [S2]
*   **Strengths:** Intuitively shows flow paths and connectivity; effective for identifying vortices, shear, and expansion/contraction (via stream tubes/ribbons). [S8, unofficial]
*   **Limitations:** Can become cluttered if too many seeds are used; requires careful placement (e.g., adaptive seeding or user interaction). [S8, S15, unofficial] In unsteady flows, streamlines do not represent actual particle paths (pathlines do). [S4, S8, unofficial]
*   **Precision:** Integration is often performed in double precision to maintain accuracy, while output is stored in single precision to save memory. [S9, unofficial]

## Background
Stream lines were introduced as a fundamental technique for visualizing vector fields, emulating physical experiments like smoke or dye injection [S8, unofficial]. The method relies on solving the ordinary differential equation $\frac{d\mathbf{r}}{dt} = \mathbf{v}(\mathbf{r})$. [S1, unofficial] Implementations vary in integrator choice: Euler integration is used for simplicity or time-averaged fields [S1, S7, unofficial], while Runge-Kutta methods (4th or 6th order) are employed for higher accuracy in real-time or precise tracing [S5][S13, unofficial][S14]. The technique has been widely implemented in scientific visualization toolkits like VTK/ParaView [S3, unofficial] and GPU-based systems like CUDA implementations for real-time rendering [S9, S13, unofficial]. It is also used in medical imaging for blood flow and neural connectivity tracking (e.g., Angiotool) [S1, unofficial].

## Sources
[S1] Angiotool : a tool for interactive visualization of MRI vector and tensor fields, https://doi.org/10.82444/warw.33642268, fetched 2026-10-26 (unofficial)
[S2] MovieMaker: A Parallel Movie-Making Software for Large Scale Simulations, https://archive.org/details/arxiv-physics0601211, fetched 2026-10-26
[S3] cjcamp16/sciviz-paraview, https://github.com/cjcamp16/sciviz-paraview, fetched 2026-10-26 (unofficial)
[S4] Multi-Field Visualization, https://kluedo.ub.rptu.de/files/2291/_diss.pdf, fetched 2026-10-27 (unofficial)
[S5] Adaptive Multi-valued Volume Data Visualization Using ..., https://web.cs.ucdavis.edu/~hamann/GrayLinsenHamannJoy2003.pdf, fetched 2026-10-27
[S6] GPU-assisted Multi-field Video Volume Visualization, https://www.semanticscholar.org/paper/b3eb5a9069e8d00fa52149b0ff85554801f0f917, fetched 2026-11-04 (unofficial)
[S7] Visualization of Surfaces and 3D Vector Fields, https://digital.library.unt.edu/ark:/67531/metadc3235/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
[S8] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
[S9] Realtime visualization of 3D vector fields using CUDA | Marek's blog, https://marekfiser.com/projects/realtime-visualization-of-3D-vector-fields-using-CUDA/, fetched 2026-10-28 (unofficial)
[S10] Interactive Visual data analysis | Daniel Suttor, https://dasutt.github.io/stories/interactive-visual-data-analysis/, fetched 2026-10-28 (unofficial)
[S11] User's Guide - Visualization Techniques, https://theochem.mercer.edu/dxdocs/pages/usrgu063.htm, fetched 2026-10-28
[S12] Visualization methods for high-resolution, transient, 3-D, finite element situations, https://digital.library.unt.edu/ark:/67531/metadc686501/?q=tensor field visualization volume, fetched 2026-10-29 (unofficial)
[S13] NightElfik/Vector-field-visualization-using-cuda NightElfik/Vector-field-visualization-using-cuda on GitHub, https://github.com/NightElfik/Vector-field-visualization-using-cuda, fetched 2026-10-29 (unofficial)
[S14] IMMERSIVE VR VISUALIZATIONS BY VFIVE PART 1: DEVELOPMENT, https://doi.org/10.1142/s1793962313400035, fetched 2026-10-29
[S15] 第9 章：科学可视化, http://simingchen.me/smart-textbook/ch9/index.html, fetched 2026-10-30 (unofficial)
[S16] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
[S17] PDF Tensor Field Visualization - ETH Z, https://cgl.ethz.ch/teaching/scivis_common/stuff/StuttgartCourse/VIS-Modules-08-Tensor_Field_Visualization.pdf, fetched 2026-10-28 (unofficial)
