# depth2point
3D viewer with converting depth buffer to 3d points

# Requirements
* CMake (4.0 or later ) 
  * It works on CMake 3.x. Change CMakeLists.txt
* OpenGL
* GLEW
* GLFW
* Eigen 3 or later

# Build 
``` :shell
mkdir build
cd build
cmake ..
make
make check
```
# Usage
```:shell
./depth2point input.ply
```
* Press D to extract depth buffer, converting it to point cloud and save it to input-XXXX.ply
 
# Acknowlegment
* sample_mesh.ply was created by Meshlab.
* mi/*.hpp are developed by myself (Takashi Michikawa)
