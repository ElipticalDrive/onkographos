# Surface representation

Also called: Surface With Edges Representation

## Overview
Surface representation relies on extracting a surface mesh from a volumetric dataset and rendering it as a solid surface [S1][S2]. It is distinct from volume rendering, which displays the entire dataset as a translucent cloud, and from outline or point representations, which show only boundaries or discrete samples [S1][S2].

## How it works
**Inputs:** A volumetric dataset (e.g., CT scan, scalar field) and contour threshold values for extraction [S3, unofficial].
**Outputs:** A rendered image of a solid surface, optionally with cell boundaries highlighted [S1][S2].

**Data Structures:**
The method typically operates on a polygon mesh structure (e.g., `vtkPolyData`) containing points (3D coordinates), polygons (typically triangles referencing point indices), and optional normals for shading [S3, unofficial].

**Steps:**
1. Construct input data by loading the volumetric dataset [S3, unofficial].
2. Extract isosurfaces for target structures using the volume dataset and specified contour values (e.g., skin=100, bone=200, lowered from ideal values like 500/1150 due to RAM constraints) [S3, unofficial].
3. Apply a normal generation filter to the extracted mesh to create smooth surface shading; higher filter values treat shared edges as "sharp" [S3, unofficial].
4. Convert the polygon mesh into triangle strips to reduce draw calls and accelerate rendering [S3, unofficial].
5. Optionally create an outline filter to draw the dataset's bounding box in a specified color (e.g., RGB 0.0 for black) [S3, unofficial].
6. Apply coloring: either a single solid color, scalar coloring (pseudocoloring) using a data array, or HSV color mapping (Hue 0-255, 0=red; Saturation 0-255, 0-1.0 range used in method, 0=gray/faded; Value 0-255, 0=dark) which aligns with human perception of color, vibrancy, and brightness [S1][S2][S3, unofficial].
7. Configure the renderer (e.g., 512 x 512 pixels), set the background color (RGB 0.0 to 1.0), initialize a camera, and position it (e.g., using a `Dolly()` method toward the focal point) [S3, unofficial].
8. Render the solid surface; for "Surface With Edges", simultaneously highlight the cell boundaries [S1][S2].

**Edge Cases and Pitfalls:**
*   RAM constraints may force lowering contour thresholds or simplifying meshes [S3, unofficial].
*   The normal filter's sharpness threshold affects shading: too low causes faceting, too high loses geometric creases [S3, unofficial].
*   Opacity controls visibility: 0 is transparent, 1 is fully opaque [S1][S2].

## Subtopics

### [Polygonization](21856-polygonization.md)
Polygonization represents extracted surfaces as a collection of polygons, typically triangles, for rendering with standard graphics software. It reconstructs the 3D surface of structures based on segmentation and intensity values, decoupling surface extraction from rendering to leverage optimized rasterization pipelines.

### Surface Rendering with Multiplanar Reconstruction
This technique generates static 2D pictures from the volume data rather than a dynamic 3D image [S3, unofficial]. It is considered inferior for flexible reconstruction with colors and shades compared to full 3D surface representations because it lacks the ability to rotate and explore the object in three dimensions [S3, unofficial].

### Shell-rendering
Shell-rendering is a surface-based splatting method that extracts a thin or thick surface or contour from the volume and represents it as a closed shell of points [S4, book]. It extracts a surface or contour (possibly with segmentation) and represents it as a closed shell of points [S4, book]. It does not provide the flexibility of volume exploration via transfer functions because the original volume is discarded after surface extraction [S4, book]. It only allows a fixed geometric representation of the object [S4, book]. It is fast because the number of points is minimized and its data structure has high cache coherence [S4, book].

### Molecular Surface Rendering
This variant renders smooth molecular surfaces, including solvent accessible surfaces, electron density contours, and spherical harmonic approximations [S5, unofficial]. For solvent accessible surfaces, it bounds the volume by convex pieces of the space filling surface where a solvent sphere touches one solute atom sphere, convex pieces of tori formed when the solvent sphere rolls touching two solute atom spheres, and convex pieces of the solute sphere where it touches three solute atom spheres [S5, unofficial]. For electron density surfaces, it approximates electron density by a sum of Gaussian densities centered at atomic nuclei and takes a contour surface [S5, unofficial]. For spherical harmonic surfaces, it parameterizes the overall molecular shape by a sum of orthogonal spherical harmonic functions on the unit sphere, or equivalently, by limited total degree polynomials of the x, y, and z coordinates of the point on the unit sphere [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering solid surfaces is generally faster than volume rendering because it leverages hardware-accelerated rasterization and avoids per-ray integration [S1][S2]. Triangle strip generation is linear in the number of polygons [S3, unofficial]. Shell-rendering is particularly fast due to minimized point counts and high cache coherence [S4, book].
*   **Memory Complexity:** Requires storing the extracted mesh (vertices, indices, normals), which is significantly less than storing the full volume for ray casting but more than storing just the bounding box [S1][S2].
*   **Strengths:** High visual fidelity for solid objects; efficient rendering using standard graphics APIs; supports complex shading and lighting [S1][S2].
*   **Limitations:** Discards internal volume information because the original volume is discarded after surface extraction [S4, book]. "Surface With Edges" adds rendering overhead for the wireframe layer [S1][S2].
*   **When to Use:** When the goal is to visualize the external shape of segmented structures with high performance and realistic lighting [S1][S2].

## Background
Surface representation is implemented in visualization libraries such as the Visualization Toolkit (VTK) and ParaView [S1][S2][S3, unofficial]. The "Surface With Edges" variant provides contextual spatial awareness by highlighting the mesh topology [S1][S2]. Molecular surface rendering variants have been developed specifically for computational chemistry and biology to visualize atomic interactions [S5, unofficial].

## Sources
[S1] 4. Displaying data — ParaView Documentation 5.8.1 documentation, https://docs.paraview.org/en/v5.9.1/UsersGuide/displayingData.html, fetched 2026-10-29
[S2] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S3] Three-dimensional (3D) reconstruction of computed tomography (CT) abdominal images using visualization toolkit (VTK) / Afifah Husna Mat Saad, http://studentsrepo.um.edu.my/12107/8/afifah.pdf, fetched 2026-10-26 (unofficial)
[S4] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S5] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
