# Illustrative Style Selection and Attribute Tuning

Also called: Object Classification for Illustrative Rendering, Style Selection Strategy

## Overview
This method classifies anatomical objects into focus, context, and container categories to select appropriate rendering styles, shading, transparency, color, and silhouettes for expressive combined illustrations [S1, unofficial]. It establishes a visual hierarchy by mapping specific stylistic attributes to each category rather than relying on uniform rendering [S1, unofficial].

## How it works
The method processes a set of segmented objects extracted from medical scan data [S1, unofficial]. It assumes the input includes object segmentation labels and optionally geometric properties such as curvature and size [S1, unofficial]. The output is a rendered image where each object is styled according to its assigned category [S1, unofficial].

### Data Structures
*   **Object List**: A collection of objects, each with properties:
    *   `category`: Enum {FOCUS, CONTEXT, CONTAINER} [S1, unofficial].
    *   `doi`: Degree of Interest (float, 0.0 to 1.0), where 1.0 represents the highest interest [S1, unofficial].
    *   `geometry_type`: Enum {POINT_BASED, POLYGONAL} [S1, unofficial].
    *   `curvature_variance`: Float, used to determine suitability for point-based rendering [S1, unofficial].
    *   `nesting_level`: Integer, representing the hierarchical depth or distance from the viewer [S1, unofficial].

### Steps
1.  **Classify Objects**: Assign each object to one of three categories [S1, unofficial]:
    *   **Focus**: Objects of highest interest, such as internal organs like the kidney, heart, or colon [S1, unofficial].
    *   **Context**: Surrounding or neighboring objects that provide spatial reference [S1, unofficial].
    *   **Container**: Objects that enclose a subset of focus and context objects, such as the skin [S1, unofficial]. The source specifies that only one container object is currently defined [S1, unofficial].
2.  **Select Rendering Style**: Choose between point-based and polygonal-based rendering based on object properties [S1, unofficial]:
    *   Use **Point-Based Algorithm** if segmentation is provided, the object is of moderate or large size, and it does not exhibit extreme curvature variances [S1, unofficial]. This approach avoids the triangulation step required by polygonal methods [S1, unofficial].
    *   Use **Polygonal-Based Rendering** for container objects (which produce smoother surfaces), objects with sharp edges, and relatively thin structures [S1, unofficial].
3.  **Select Shading Style**: Assign shading to enhance distinction between categories [S1, unofficial]:
    *   **Container**: Standard or discrete shading [S1, unofficial].
    *   **Context**: Cool-to-warm shading, which makes context objects clear and distinctive [S1, unofficial].
    *   **Focus**: Halftoning, which is particularly effective for large, innermost organs [S1, unofficial].
    *   *Constraint*: Do not apply the same shading style to both container and context objects, as they become indistinguishable [S1, unofficial].
4.  **Set Degree of Transparency**: Apply transparency based on category and Degree of Interest (doi) [S1, unofficial]:
    *   **Container**: Must be very translucent [S1, unofficial].
    *   **Focus**: Rendered almost or totally opaque [S1, unofficial].
    *   **Context and other non-container objects**: Apply the degree of interest concept [S1, unofficial]. Objects at the same nesting level are assigned transparencies inversely proportional to their doi [S1, unofficial].
    *   *Formula*: Let $T$ be transparency and $doi$ be degree of interest. For objects at the same nesting level, $T \propto \frac{1}{doi}$ [S1, unofficial]. Focus objects have $doi \approx 1.0$, thus $T \approx 0$ (opaque) [S1, unofficial].
5.  **Set Color**: Assign colors to emphasize hierarchy [S1, unofficial]:
    *   **Container**: Light skin-like colors, which produce acceptable visual effects even if the container is not skin [S1, unofficial].
    *   **Focus**: Fully saturated, preferably warm colors such as red or orange [S1, unofficial].
    *   **Context**: Cooler colors than focus objects [S1, unofficial].
6.  **Set Silhouette**: Render silhouettes to improve expressiveness and shape perception [S1, unofficial]:
    *   **Focus and Context**: Always render with outlined silhouettes [S1, unofficial].
    *   **Container**: May be rendered without silhouettes [S1, unofficial].
    *   **Silhouette Thickness**: Proportional to the degree of object importance, with focus objects receiving thicker silhouettes [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard constants defined per implementation requirements [G]
LIGHT_SKIN_COLOR = (0.9, 0.8, 0.7)
WARM_SATURATED_COLOR = (1.0, 0.3, 0.1)
COOLER_COLOR = (0.2, 0.4, 0.8)
MAX_THICKNESS = 2.0
THRESHOLD_MODERATE = 1.0
THRESHOLD_EXTREME = 1.0

def apply_illustrative_style(objects, nesting_groups):
    """
    Applies illustrative style selection and attribute tuning to a list of objects.
    objects: list of dicts with keys: category, doi, curvature_variance, size, has_sharp_edges, is_thin, nesting_level
    nesting_groups: dict mapping nesting_level -> list of objects
    """
    for obj in objects:
        # Step 2: Select Rendering Style
        if obj['category'] == 'CONTAINER' or obj.get('has_sharp_edges', False) or obj.get('is_thin', False):
            obj['rendering_style'] = 'POLYGONAL'
        elif obj['category'] == 'FOCUS' and obj.get('size', 0) >= THRESHOLD_MODERATE and obj.get('curvature_variance', 0) < THRESHOLD_EXTREME:
            obj['rendering_style'] = 'POINT_BASED'
        else:
            obj['rendering_style'] = 'POINT_BASED'
            
        # Step 3: Select Shading Style
        if obj['category'] == 'CONTAINER':
            obj['shading_style'] = 'STANDARD'
        elif obj['category'] == 'CONTEXT':
            obj['shading_style'] = 'COOL_TO_WARM'
        else:
            obj['shading_style'] = 'HALFTONING'
            
        # Step 4: Set Degree of Transparency
        if obj['category'] == 'CONTAINER':
            obj['transparency'] = 0.9
        elif obj['category'] == 'FOCUS':
            obj['transparency'] = 0.0
        else:
            # Inverse proportionality to doi within same nesting level [G]
            level_objs = nesting_groups.get(obj.get('nesting_level', 0), [])
            doi_sum = sum(o['doi'] for o in level_objs) if level_objs else 1.0
            obj['transparency'] = 1.0 - (obj['doi'] / doi_sum)
            
        # Step 5: Set Color
        if obj['category'] == 'CONTAINER':
            obj['color'] = LIGHT_SKIN_COLOR
        elif obj['category'] == 'FOCUS':
            obj['color'] = WARM_SATURATED_COLOR
        else:
            obj['color'] = COOLER_COLOR
            
        # Step 6: Set Silhouette
        if obj['category'] in ('FOCUS', 'CONTEXT'):
            obj['has_silhouette'] = True
            obj['silhouette_thickness'] = obj['doi'] * MAX_THICKNESS
        else:
            obj['has_silhouette'] = False
            obj['silhouette_thickness'] = 0.0
```

### Parameters and Edge Cases
*   **Thresholds**: `THRESHOLD_MODERATE`, `THRESHOLD_EXTREME`, and `MAX_THICKNESS` are implementation-specific constants not defined in the source [G].
*   **Nesting Level**: The transparency formula requires objects to be grouped by nesting level; if nesting levels are not explicitly defined, a fallback strategy such as global doi normalization must be used [G].
*   **Container Definition**: The source notes that only one container object is typically defined [S1, unofficial].
*   **Curvature Variance**: Extreme curvature variances disqualify an object from point-based rendering, requiring polygonal-based rendering instead [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Not given in the sources.
*   **Strengths**: Provides a clear visual hierarchy and enhances shape perception through silhouettes [S1, unofficial].
*   **Limitations**: Relies on accurate segmentation and classification, and the single-container assumption may not hold for all anatomical scenes [S1, unofficial].
*   **When to Use**: Medical visualization where specific organs need to be highlighted against surrounding structures and the body surface [S1, unofficial].
*   **When Not to Use**: Scenes without clear hierarchical relationships or where photorealism is preferred over illustrative clarity [S1, unofficial].

## Background
The method integrates point-based and polygonal rendering algorithms with different shading styles to create a flexible illustration system tested on segmented models [S1, unofficial]. It builds on the concept of Degree of Interest for transparency control [S1, unofficial]. The approach was developed for expressive anatomical illustrations and is applicable to computer and robot-assisted surgery contexts [S1, unofficial].

## Sources
[S1] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patient data, https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)
