# Contour and Line Extraction


## Overview
Contour and Line Extraction methods identify and render 1D intersection curves or 2D boundary lines within volumetric data, rather than generating full 2D surfaces [G]. This family solves the problem of visualizing sparse linear features, such as view-dependent silhouettes, crest lines, or specific boundary contours, which are often obscured or computationally expensive to extract as full isosurfaces [G]. Unlike [Isosurface extraction](30-isosurface-extraction.md) methods that produce closed 2D meshes (e.g., [Marching Cubes](23845-marching-cubes.md)), these methods output 1D loops or line segments, making them output-sensitive and efficient for sparse features [G].

## Shared principles
The family operates on a discretized domain where each cell contains scalar values at its vertices [G]. The core mechanism defines implicit scalar fields whose zero-crossings determine the target curves [G]. For a single field $\phi$, an isosurface is defined by $\phi(\mathbf{x}) = \tau$ [G]. For line extraction, a second field $c(\mathbf{x})$ is introduced, and the target curve is the intersection where $\phi(\mathbf{x}) - \tau = 0$ and $c(\mathbf{x}) = 0$ [G]. Algorithms traverse the grid to locate cells containing zero-crossings for all relevant fields, compute intersection points on cell faces via linear interpolation, and connect these points into continuous loops or paths [G].

## Subtopics

### [Surface Tessellation from Iso-Contours](3696-surface-tessellation-from-iso-contours.md)
Represents 3D iso-surfaces by generating polygonal meshes from stacks of 2D contours extracted from consecutive parallel slices. It differs from [Marching Cubes](23845-marching-cubes.md) by operating on extracted boundary curves rather than the scalar field directly, and from [Marching Lines](13118-marching-lines.md) by explicitly constructing a surface ribbon between contours. Choose this when visualizing volumetric structures via slice-based reconstruction.

### [Marching Lines for Volumetric Contour Extraction](13112-marching-lines-for-volumetric-contour-extraction.md)
Extracts sparse linear features by tracing intersection curves between an isosurface and a 'contour surface' defined by the view direction. It avoids full volume traversal using a randomized seed-and-traverse framework. Choose this for interactive, view-dependent silhouette extraction from volumetric data. It differs from [Flexible Isosurface](23822-flexible-isosurface.md) by focusing on 1D lines rather than 2D surfaces.

### [Marching Lines](13118-marching-lines.md)
Generalizes Marching Cubes to extract 1D intersection curves formed by two implicit scalar fields (e.g., isosurface and silhouette/crest line fields). It identifies feature curves by locating zero-crossings of both fields and connecting intersection points on voxel faces. Choose this for general feature curve extraction (silhouettes, crest lines) where output sensitivity is required.

### [Flexible Isosurface](23822-flexible-isosurface.md)
Extends standard isosurface visualization by allowing individual contours to be displayed, manipulated, and annotated at different isovalues using a contour tree. Choose this when interactive exploration of multiple topological features with distinct thresholds is needed. It differs from standard methods by leveraging the contour tree to manage independent contours.

### [Intelligent Scissors for 3D Volume Surface Contour Detection](24265-intelligent-scissors-for-3d-volume-surface-contour-detection.md)
An interactive tool for detecting global optimal boundaries on the surface of volumetric data using a 3D stylus. It operates directly on the 3D surface voxel graph, ensuring view-independence. Choose this for user-guided segmentation where the user defines start and end points. It differs from automatic methods by being interactive and user-guided.

### Contour Image Extraction
Extraction of contour information from an image to be used by deformable models or other processes, based on neighborhood notions or signal derivatives [S1, unofficial].
*   Treat the image as a sampling of a multi-dimensional signal. Contours are locations of strong signal variations (derivative) [S1, unofficial].
*   Compute the gradient image representing signal variations in two orthogonal directions [S1, unofficial].
*   Apply a simple threshold to the gradient image to indicate the presence or absence of a contour [S1, unofficial].
*   Calculate the gradient at each point using derivative filters, such as the Sobel operator (easy to implement) or the Canny-Deriche operator (more precise but complex) [S1, unofficial].
*   Alternatively, exploit zero-crossings of the second derivative to detect contours [S1, unofficial].
*   Transform the image into a function where grayscale represents altitude, deduce an analytical formulation, and extract the derivative [S1, unofficial].
*   Use mathematical morphology methods to calculate contour information [S1, unofficial].

## Background
The concept of extracting contours from discrete data dates back to the early days of computer graphics [G]. The foundational work on contour extraction from 2D images using gradient-based methods is described in [S1, unofficial], which details derivative filters (Sobel, Canny-Deriche) and zero-crossing detection. The generalization to 3D volumetric data for line extraction, specifically "Marching Lines," was introduced to efficiently render view-dependent silhouettes and other feature curves without the overhead of full surface meshing [G]. The method relies on the intersection of the isosurface and a contour surface defined by the view vector [G].

## Sources
[S1] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)
