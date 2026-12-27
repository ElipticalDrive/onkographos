# Outline and Contour Generation

Also called: Outline Representation

## Overview
Outline and Contour Generation encompasses techniques that render explicit geometric boundaries—such as silhouettes, object contours, and topological edges—to enhance the perceptual clarity of volumetric data [G]. It solves the problem of ambiguous depth perception and object discrimination in complex scenes by converting detected edges into line primitives or stylized strokes [G].

## Shared principles
The family shares the fundamental goal of enhancing perceptual clarity through non-photorealistic edge representation [G]. Common mechanisms include identifying boundaries based on local volumetric properties (such as the normalized gradient $\nabla f_n$) or image-space properties, and converting detected edges into line primitives or stylized strokes [G]. These methods build on the parent family's fragment-level illumination and feature abstraction [Parent](40-illustrative-and-non-photorealistic-volume-rendering.md) [G].

## Subtopics

### [Object Contour NPR](787-object-contour-npr.md)
Generates view-dependent line primitives demarcating areas where an object's surface turns away from the viewer. It relies exclusively on gradient magnitude and orientation rather than predefined classification functions or isosurface extraction.

### [Image Space Outline Generation](788-image-space-outline-generation.md)
A post-processing technique that extracts edges from rendered depth or normal maps. It leverages depth differences and normal discontinuities to define object boundaries, relying on the depth buffer for simplicity.

### [Lasso Contour Rendering](1855-lasso-contour-rendering.md)
An interactive technique where users manually define regions of interest via a free-form selection tool, rendered as a contour overlay. It isolates specific features by combining user-guided spatial selection with contour visualization [G].

### [Curvature-Controlled Style Contours](5350-curvature-controlled-style-contours.md)
Generates silhouettes with perceptually constant thickness by regulating the contour detection threshold based on normal curvature. It explicitly incorporates local geometric curvature into the fragment shader logic to maintain visual consistency.

### [Silhouette Rendering](7959-silhouette-rendering.md)
Enhances perceptual clarity by explicitly rendering object boundaries as stylized lines or disks in object space. It operates on pre-segmented data and uses hidden line removal to resolve visibility.

### [Topological Landscape](8481-topological-landscape.md)
Maps the topological structure of a scalar field onto a 3D terrain model. It creates an abstract, auxiliary 3D representation where topological events are encoded as geometric features, differing from methods that render edges directly in volume or image space.

### [Suggestive Contour Extraction](13101-suggestive-contour-extraction.md)
Identifies surface locations where radial curvature is zero and its directional derivative towards the camera is positive. It reveals convex ridges that are occluded from the current viewpoint, complementing standard contours.

### [Bounding Wall Contour Overlay](16354-bounding-wall-contour-overlay.md)
Renders line contours of a reference scalar field on the vertical bounding walls of a 3D volume. It provides spatial context without occluding the main subject by placing annotations on the scene's geometric boundaries.

### [Contour Correspondence via Object Set Overlap](17217-contour-correspondence-via-object-set-overlap.md)
Determines contour correspondence in time-varying scalar fields by checking for overlap between associated upper and lower object sets. It avoids higher-dimensional interpolations and offers flexibility via an overlap threshold $\epsilon$.

### [Tube Outline Effect](17620-tube-outline-effect.md)
Constructs a tubular contour around volumetric features to clarify borders. It operates directly on 3-D field data and meshes, generating explicit 3-D tube geometry from the projected silhouette rather than 2-D lines.

### [Outline Drawing](22208-outline-drawing.md)
Renders a dataset by displaying only its geometric boundaries, typically as a wireframe or bounding box. It relies on simple geometric primitives rather than scalar gradients or image-space discontinuities.

### [Probabilistic Silhouette Search](22281-probabilistic-silhouette-search.md)
A spatial coherence-based heuristic for detecting and tracing silhouette edges on polygonal meshes. It limits the initial search space and leverages adjacency information to trace outlines rapidly.

### [Hidden Line Removal](22782-hidden-line-removal.md)
Hides line segments occluded by solid objects when rendering wireframe representations. It operates directly on wireframe primitives to resolve visibility [G].

### Ghosted Views with Contours
Ghosted Views with Contours is a technique that reduces visual clutter in occluded regions by switching the representation of context objects to contours [S2, unofficial]. It involves pre-segmenting the most interesting internal structures (e.g., small internal organs) and identifying context information (e.g., the body) that obscures them [S2, unofficial]. In areas of occlusion, the visual representation of the context object is reduced to contours to provide a clear view of the interesting internal organ [S2, unofficial].

### 2D Stroke to 3D Line Picking
2D Stroke to 3D Line Picking is a method that locates the intended location of a 2D stroke in 3D space by finding the 3D line that is a projection of the 2D stroke and fits contours in the data best, defined by the dot product of the normal vector of the extruded stroke and the gradient in the data [S3]. Unlike methods applicable to any position in the rendering, this technique only works at contours of objects and segments objects whose contour best fits the stroke, which may not be the most visible objects [S3].

### glOffset Silhouette Fattening
glOffset Silhouette Fattening is an extension by Gooch et al. and Raskar using OpenGL's `glOffset()` to translate objects for silhouette extraction [S4]. The process initially renders all front-facing polygons in white [S4]. The depth test is then switched to 'equal to', and back-facing polygons are 'fattened' by shifting corner vertices [S4]. Finally, back-facing polygons are rendered in black, appearing as silhouettes of the required width [S4].

## Background
The concept of outline representation is described as the fastest way of rendering a dataset since only the bounding box is rendered [S1]. It is often used in conjunction with other representations like Points, Surface, and Volume [S1].

## Sources
[S1] 4. Displaying data — ParaView Documentation 5.8.1 documentation, https://docs.paraview.org/en/v5.9.1/UsersGuide/displayingData.html, fetched 2026-10-29
[S2] Illustrative Visualization for Medicine and Science, https://doi.org/10.2312/egt.20061068, fetched 2026-10-26 (unofficial)
[S3] WYSIWYP: What You See Is What You Pick, https://doi.org/10.1109/tvcg.2012.292, fetched 2026-11-05
[S4] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
