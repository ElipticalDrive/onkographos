# Semantic Shader Augmentation

Also called: dynamic shader generation for semantic mapping

## Overview
Semantic Shader Augmentation is a technique that automatically extends an input GPU shader program with rule-based rendering functionality, replacing static visualization mappings with dynamic mappings defined by semantic rules and fuzzy membership functions [S1]. It solves the problem of rigid, hard-coded semantic layers by allowing arbitrary existing shaders to be dynamically augmented with minimal overhead, enabling domain experts to explore different semantic mappings without programming skills [S1]. Unlike siblings like [Saliency-based Opacity Modulation](7041-saliency-based-opacity-modulation.md) which modulate opacity based on pre-computed saliency, this method generates the mapping logic itself on the fly based on user-defined graphical rules [S1].

## How it works
The method operates as a two-step augmentation process applied to an initial input shader program (e.g., GLSL) [S1]. The input shader may contain special tags surrounding variables of potential interest [S1].

### Inputs and Outputs
*   **Input:** An initial shader source file containing GLSL code and dedicated tags [S1].
*   **Output:** An augmented shader program dynamically loaded into the GPU, capable of evaluating semantic rules and rendering the result to a texture or screen [S1].

### Data Structures and Layout
1.  **Semantic Tags:** Shader variables are marked with dedicated tags containing three pieces of information: a specifier, the name, and the type of the associated variable [S1]. These tags define variables as either *semantic data properties* (input domain) or *visual attributes* (output co-domain) [S1].
2.  **Membership Functions:** Implemented as single-channel textures [S1]. The dimensionality of the texture matches the number of dimensions of the represented data properties (e.g., a 1D texture for a 1D attribute) [S1].
3.  **Semantic Property Image:** A texture generated during Step 1 where semantic data dimensions are mapped to texture color channels: the blue channel is used for one-dimensional variables, and all three channels (RGB) are used for three-dimensional variables [S1].

### Algorithm Steps

**Step 1: Generate Semantic Property Visualizations**
This step renders images of the semantic data properties so users can define semantics by analogy [S1].

1.  **Parse and Tag:** The system parses the input shader source file to detect tags defining variables as semantic entities [S1].
2.  **Raycasting and Compositing:** The system performs raycasting, compositing values assigned to the semantic variables during the execution of the input shader [S1].
3.  **Compositing Method:** Users select one of three compositing methods: averaging, maximum, or slicing [S1].
4.  **Mapping to Color:** The composite value is mapped to a visible color range by multiplying it with a user-adjustable mapping factor [S1].
5.  **Channel Assignment:** The resulting composite value is written to the texture using the channel assignment rules (Blue for 1D, RGB for 3D) [S1].

**Step 2: Augment with Fuzzy Rule Evaluation**
This step enhances the shader to evaluate a semantic rule base using fuzzy-logic arithmetics [S1].

1.  **Code Generation:** A copy of the shader file is created in main memory [S1]. The system extends it with required functionality for evaluating fuzzy visualization rules and defining semantics by analogy [S1].
2.  **Injection:** The required functionality is inserted at the locations indicated by the detected tags in the shader code [S1].
3.  **Fuzzy Logic Implementation:** The augmented shader implements fuzzy-logic arithmetics to evaluate illustration rules [S1]. Attributes of interest are interpreted as fuzzy sets, where membership functions describe the attributes' contributions to the mapping [S1].
4.  **Rule Evaluation:** The shader evaluates rules that map membership-function values of a data property to values of a parameterized visual attribute [S1].
5.  **Dynamic Loading:** The resulting augmented code is used as a dynamically loaded shader program, allowing the input-shader code to be edited during runtime [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def semantic_shader_augmentation(input_shader_source, tags, compositing_method, mapping_factor):
    """
    Augments an input shader with semantic rule evaluation capabilities.
    
    Args:
        input_shader_source (str): The original GLSL source code.
        tags (list): List of dicts with keys 'specifier', 'name', 'type'.
        compositing_method (str): 'averaging', 'maximum', or 'slicing'.
        mapping_factor (float): User-adjustable factor for mapping composite values.
        
    Returns:
        str: The augmented shader source code.
    """
    # 1. Parse tags to identify semantic data properties and visual attributes
    data_properties = [t for t in tags if t['specifier'] == 'DATA_PROPERTY']
    visual_attributes = [t for t in tags if t['specifier'] == 'VISUAL_ATTRIBUTE']

    # 2. Generate Step 1 code: Render semantic properties to texture
    # Maps composite values to visible color range using channel assignment
    step1_code = f"""
    // Step 1: Semantic Property Renderer
    float composite = 0.0;
    for (int i = 0; i < num_samples; ++i) {{
        float val = sample_semantic_property(i); // Source does not specify exact sampling routine [G]
        if (compositing_method == "maximum") composite = max(composite, val);
        else if (compositing_method == "averaging") composite += val;
        // Slicing method selects a specific slice; implementation depends on raycasting loop [G]
    }}
    if (compositing_method == "averaging") composite /= num_samples;
    float mapped_value = composite * {mapping_factor};

    // Channel assignment: 1D uses blue, 3D uses RGB
    if (property_dimension == 1) output_color.b = mapped_value;
    else if (property_dimension == 3) output_color.rgb = vec3(mapped_value);
    """

    # 3. Generate Step 2 code: Fuzzy rule evaluation
    # Implements fuzzy-logic arithmetics for visual attributes [S1]
    step2_code = """
    // Step 2: Fuzzy Rule Evaluator
    // Membership functions are single-channel textures matching data property dimensionality [S1]
    float membership = texture(membership_function_texture, data_value).r;
    // Rule evaluation applies fuzzy-logic arithmetics to map membership to visual attributes [S1]
    // Specific rule logic is defined by the user interface and injected here [G]
    visual_attribute_value = evaluate_fuzzy_rule(membership); // Source does not specify exact rule engine [G]
    """

    # 4. Inject generated code at tag locations
    augmented_shader = input_shader_source
    for tag in tags:
        tag_pattern = f"// {tag['specifier']} {tag['name']} {tag['type']}"
        if tag['specifier'] == 'DATA_PROPERTY':
            augmented_shader = augmented_shader.replace(tag_pattern, step1_code, 1)
        elif tag['specifier'] == 'VISUAL_ATTRIBUTE':
            augmented_shader = augmented_shader.replace(tag_pattern, step2_code, 1)

    return augmented_shader
```

### Parameters
*   **Compositing Method:** Selectable by the user from averaging, maximum, or slicing [S1].
*   **Mapping Factor:** A user-adjustable factor multiplied with the composite value to map it to a visible data range [S1].

### Edge Cases and Pitfalls
*   **Tagging Time:** Identifying and tagging suitable semantic variables can be time-consuming [S1]. However, this process is performed only once by a visualization expert before the domain expert uses the abstract control [S1].
*   **Dimensionality:** Membership functions must match the dimensionality of the data properties [S1]. 1D properties use 1D textures (blue channel), while 3D properties use 3D textures (RGB channels) [S1].
*   **Precision and Boundaries:** The mapping factor scales the composite value linearly; extreme values may clip or saturate the output texture [S1].

## Subtopics

### Graphically Specified Visualization Rules
A method for determining the mapping from semantic data properties to visual attributes using rules that are graphically specified and evaluated using fuzzy-logic arithmetics [S1]. Unlike formal and textual rule formulations which are considered rigid and non-exploratory, this method combines rule-based rendering with graphical user interfaces for defining multi-dimensional mappings [S1]. It adds functionality to evaluate fuzzy visualization rules to the augmented shader, interpreting attributes of interest as fuzzy sets where membership functions describe the attributes' contributions to the mapping [S1]. Visual attributes, such as color, opacity, or parameters of sparseness or stylized shading, are the output entities for this mapping [S1].

## Operating characteristics
*   **Time Complexity:** The initial parsing and code generation are performed once per session or when the input shader changes [S1]. Runtime performance depends on the complexity of the fuzzy rule evaluation and the number of semantic properties, but the overhead is minimal compared to hard-coded solutions [S1].
*   **Memory Complexity:** Requires storage for the augmented shader program, membership function textures (dimensionality matching data properties), and semantic property images [S1].
*   **Strengths:** Allows quick exploration of different semantic mappings for different visualization techniques without individual hard-coding [S1]. Enables domain experts to create interactive illustrations on an abstract level without programming skills [S1].
*   **Limitations:** Identifying and tagging suitable semantic variables is time-consuming and requires a visualization expert [S1]. The method relies on the input shader containing appropriate tags and variables [S1].
*   **When to Use:** When dynamic, rule-based semantic mapping is needed for arbitrary existing shaders, and when domain experts require an abstract, graphical interface for controlling visualization parameters [S1].

## Background
Semantic Shader Augmentation was proposed by Rautek et al. in 2011 [S1]. It extends the flexibility and exploration capabilities of the original semantic-layers approach, which used hard-coded rule-based rendering functionality [S1]. The method builds on the concept of semantics by analogy, where attributes are interpreted as fuzzy sets [S1]. It differs from UberShader and SuperShader, which combine pre-coded shader fragments, by generating code fragments entirely on the fly [S1].

## Sources
[S1] Semantics by analogy for illustrative volume visualization, https://doi.org/10.1016/j.cag.2011.10.006, fetched 2026-10-26
