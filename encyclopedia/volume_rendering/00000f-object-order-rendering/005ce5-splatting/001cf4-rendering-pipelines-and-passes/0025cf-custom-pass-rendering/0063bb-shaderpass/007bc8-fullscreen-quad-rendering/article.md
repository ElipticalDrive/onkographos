# Fullscreen Quad Rendering

Also called: Fullscreen Quad Shader

## Overview
Renders a fullscreen quad using a vertex and fragment shader to display a texture [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A texture resource (e.g., `render_target`) containing the image data to be displayed [S1, unofficial].
- **Output**: The framebuffer, displaying the texture mapped to the viewport [S1, unofficial].

**Data Structures**
The method relies on a `GLResources` struct to manage GPU state [S1, unofficial]:
- `GLuint program`: The compiled and linked shader program.
- `GLuint pbo[2]`: An array of two Pixel Buffer Objects (PBOs) used for data transfer or CUDA interop.
- `cudaGraphicsResource* cuda_pbo_resource[2]`: CUDA graphics resources registered with the PBOs.
- `gs::gl::FullscreenQuad quad`: The geometry object representing the fullscreen quad.
- `gs::gl::Texture render_target`: The texture holding the image to be displayed.

**Parameters**
- `WINDOW_WIDTH`, `WINDOW_HEIGHT`: Integer dimensions defining the viewport size, used for buffer allocation [S1, unofficial].
- `GL_DYNAMIC_DRAW`: Usage hint for buffer allocation, indicating frequent updates [S1, unofficial].
- `cudaGraphicsRegisterFlagsWriteDiscard`: Flag for PBO registration with CUDA, allowing overwrites without preserving previous data [S1, unofficial].

**Steps**
1. Compile the vertex shader using `gs::gl::compileShader(GL_VERTEX_SHADER, VERTEX_SHADER_SOURCE)` and the fragment shader using `gs::gl::compileShader(GL_FRAGMENT_SHADER, FRAGMENT_SHADER_SOURCE)` [S1, unofficial].
2. Link the compiled shaders into a program object using `gs::gl::linkProgram(vs, fs)` [S1, unofficial].
3. Initialize the fullscreen quad geometry and associate it with the program using `resources.quad.init(resources.program)` [S1, unofficial].
4. Initialize the render target texture with dimensions `WINDOW_WIDTH` × `WINDOW_HEIGHT` and internal format `GL_RGBA8` using `resources.render_target.init(WINDOW_WIDTH, WINDOW_HEIGHT, GL_RGBA8)` [S1, unofficial].
5. Generate two buffer objects using `glGenBuffers(2, resources.pbo)` [S1, unofficial].
6. Allocate PBO memory with size `WINDOW_WIDTH * WINDOW_HEIGHT * 4` bytes and usage hint `GL_DYNAMIC_DRAW` using `glBufferData(GL_PIXEL_UNPACK_BUFFER, WINDOW_WIDTH * WINDOW_HEIGHT * 4, nullptr, GL_DYNAMIC_DRAW)` [S1, unofficial].
7. Register each PBO with CUDA for interop using `cudaGraphicsGLRegisterBuffer(&resources.cuda_pbo_resource[i], resources.pbo[i], cudaGraphicsRegisterFlagsWriteDiscard)` for `i` in 0..1 [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard OpenGL and CUDA constants
GL_VERTEX_SHADER = 0x8B31
GL_FRAGMENT_SHADER = 0x8B30
GL_RGBA8 = 0x8058
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_DYNAMIC_DRAW = 0x88E8
GL_TEXTURE0 = 0x84C0
GL_TEXTURE_2D = 0x0DE1

VERTEX_SHADER_SOURCE = "vertex_shader_code"
FRAGMENT_SHADER_SOURCE = "fragment_shader_code"

def compile_shader(shader_type, source):
    # Creates a shader object, assigns source, and compiles it
    pass

def link_program(vs, fs):
    # Attaches shaders to a program object and links it
    pass

def init_fullscreen_quad(resources, WINDOW_WIDTH, WINDOW_HEIGHT):
    vs = compile_shader(GL_VERTEX_SHADER, VERTEX_SHADER_SOURCE)
    fs = compile_shader(GL_FRAGMENT_SHADER, FRAGMENT_SHADER_SOURCE)
    resources.program = link_program(vs, fs)
    resources.quad.init(resources.program)
    resources.render_target.init(WINDOW_WIDTH, WINDOW_HEIGHT, GL_RGBA8)
    resources.pbo = [0, 0]
    glGenBuffers(2, resources.pbo)
    size_bytes = WINDOW_WIDTH * WINDOW_HEIGHT * 4
    for i in range(2):
        glBufferData(GL_PIXEL_UNPACK_BUFFER, size_bytes, None, GL_DYNAMIC_DRAW)
    for i in range(2):
        cudaGraphicsGLRegisterBuffer(resources.cuda_pbo_resource[i], resources.pbo[i], cudaGraphicsRegisterFlagsWriteDiscard)

def render(resources):
    glActiveTexture(GL_TEXTURE0)
    glBindTexture(GL_TEXTURE_2D, resources.render_target.id)
    glUseProgram(resources.program)
    resources.quad.draw()

def vertex_shader(aPosition):
    gl_Position = vec4(aPosition.x, aPosition.y, 0.0, 1.0)
    return gl_Position

def fragment_shader(vTexCoord, tex):
    fragColor = texture(tex, vTexCoord)
    return fragColor
```

**Edge Cases and Pitfalls**
Not given in the sources.

## Operating characteristics
Not given in the sources.

## Background
Used in the provided renderer to present the final composited image [S1, unofficial].

## Sources
[S1] yangyonggit/gaussian-splatting-renderer, https://github.com/yangyonggit/gaussian-splatting-renderer, fetched 2026-11-03 (unofficial)
