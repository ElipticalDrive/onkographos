# Ray-based Picking


## Overview
Ray-based picking constructs a selection ray from user input to identify target objects in volume rendering [G]. It is distinguished from [Object Manipulation](22032-object-manipulation.md) and [Brush-based Interaction](22851-brush-based-interaction.md) by its reliance on discrete ray-object intersection tests [G], and from [Brushing and Linking with Hilbert Codes](10912-brushing-and-linking-with-hilbert-codes.md) by its focus on single-point selection [G].

## Shared principles
All methods in this family share the core mechanism of constructing a ray from user input and testing it against scene geometry or data volume [G].

1. **Ray Construction**: A ray $R(t) = O + tD$ is defined, where $O$ is the origin and $D$ is the direction vector [G]. The origin and direction are derived from user input (e.g., screen coordinates, hand position) [G].
2. **Intersection Testing**: The ray is tested against scene objects or volume data [G]. For volume data, this involves sampling the data along the ray path to analyze profiles (e.g., opacity, data values) [S1].
3. **Selection Resolution**: When multiple intersections occur, a disambiguation strategy is applied [G]. Common strategies include:
   * **First-hit**: Selecting the first intersected object [S1].
   * **Threshold-based**: Selecting objects where sampled data values or accumulated opacity exceed a specific threshold [S1].
   * **Feature Matching**: Matching ray profile samples against expected data curves or derivatives to identify specific structures [S1].

## Subtopics

### [Image Plane Selection](7252-image-plane-selection.md)
Image plane selection is a ray-based method where 3D objects are projected onto a 2D image plane, and a cursor defines a perpendicular ray to select the first intersected object. It is distinguished from standard mouse picking by its adaptation to stereoscopic and immersive 3D displays, where a well-defined physical image plane may not exist. Unlike [3D Cell Picking with Trackball Camera](18645-3d-cell-picking-with-trackball-camera.md), which relies on direct 3D coordinate mapping, this method projects the selection intent onto a 2D surface to resolve depth ambiguity.

* **When to choose**: Use for stereoscopic or immersive displays where standard 2D-to-3D mapping is ambiguous, or when a "one-eyed cursor" is required for precise selection.
* **Link**: [Image Plane Selection](7252-image-plane-selection.md)

### [3D Cell Picking with Trackball Camera](18645-3d-cell-picking-with-trackball-camera.md)
An interaction method extending VTK's trackball camera to allow 3D coordinate picking via left mouse button click. It maps 2D screen events to 3D world coordinates by querying a `vtkCellPicker` against the default renderer, distinct from [Image Plane Selection](7252-image-plane-selection.md) which operates strictly in 2D [G].

* **When to choose**: Use in VTK-based applications requiring direct 3D coordinate retrieval from screen clicks, particularly for geometric cell selection.
* **Link**: [3D Cell Picking with Trackball Camera](18645-3d-cell-picking-with-trackball-camera.md)

### Contextual Picking
A picking method tailored to medical data in DICOM format that uses meta information to deduce intended anatomical parts and matches initial user-specified ray profile samples against the data curve along the viewing ray [S1]. Unlike WYSIWYP, it requires metadata (DICOM) and searches for features in the data rather than in the visible rendering (profile of accumulated opacity) [S1].

### Multi-View Ray Intersection Picking
A two-click method where the user clicks on the desired location from two different viewing directions, and the picked position is the (fuzzy) intersection of the two viewing rays [S1]. Requires the desired location to be visible from both viewing directions, whereas WYSIWYP provides picking with only one mouse click from one viewing direction [S1].

## Background
Ray-based picking has been a fundamental interaction technique in volume rendering since the early days of 3D visualization [G]. Early implementations often relied on simple first-hit strategies or opacity threshold-based picking [S1]. Tools like Voreen and Avizo adopted the first-hit approach, while VTK and ParaView employed opacity threshold methods [S1]. More sophisticated techniques emerged to address the ambiguity of selecting specific structures within dense volumes [G]. Kohlmann et al. introduced contextual picking for DICOM data, using metadata and ray profile matching to identify anatomical structures [S1]. Malik et al. used ray profiles for peeling layers, searching for features in the data via derivatives [S1]. Peng et al. proposed both one-click blob-center picking and two-click multi-view intersection methods [S1]. The WYSIWYP method was developed to provide robust picking for arbitrary data with a single click, searching for features in the visible rendering (accumulated opacity profile) rather than just the raw data [S1].

## Sources
[S1] WYSIWYP: What You See Is What You Pick, https://doi.org/10.1109/tvcg.2012.292, fetched 2026-11-05
