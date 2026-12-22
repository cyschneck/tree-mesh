# tree-mesh

1. Load Raw Point Cloud Data
1. Mean Shift
1. 3D Delaunay Triangulation
1. Raw Minimum Spanning Tree from lowest vertex
1. Prune Raw MST
1. Smooth MST
1. Simplify MST via Single Child Collapse and merging
1. Cylinders along MST
1. Single QSM mesh
1. Branches in QSM mesh

Based on workflow from:

Du, S., Lindenbergh, R., Ledoux, H., Stoter, J., & Nan, L. (2019). _AdTree: Accurate, Detailed, and Automatic Modelling of Laser-Scanned Trees_. Remote Sensing, 11(18), 2074. https://doi.org/10.3390/rs11182074 

| Mesh Generation  | Tree  | Canopy |
|----------|-------|--------|
| Raw Point Cloud   | ![alt text](readme_examples/1_point_cloud.png "raw point cloud")  | ![alt text](readme_examples/1a_point_cloud.png "raw point cloud")     |
| Mean Shift   | ![alt text](readme_examples/2_mean_shift.png "mean shift")  | ![alt text](readme_examples/2a_mean_shift.png "mean shift")     |
| 3D Delaunay Triangulation   | ![alt text](readme_examples/3_triangle_mesh.png "3D Delaunay Triangulation")  | ![alt text](readme_examples/3a_triangle_mesh.png "3D Delaunay Triangulation")     |
| Raw MST   | ![alt text](readme_examples/4_raw_mst.png "Raw MST")  | ![alt text](readme_examples/4a_raw_mst.png "Raw MST")     |
| Pruned MST   | ![alt text](readme_examples/5_pruned_mst.png "Pruned MST")  | ![alt text](readme_examples/5a_pruned_mst.png "Pruned MST")     |
| Smoothed MST   | ![alt text](readme_examples/6_smoothed_mst.png "Smoothed MST")  | ![alt text](readme_examples/6a_smoothed_mst.png "Smoothed MST")     |
| Simplified MST   | ![alt text](readme_examples/7_merged_mst.png "Simplified MST")  | ![alt text](readme_examples/7a_merged_mst.png "Simplified MST")     |
| Cylinders along MST   | ![alt text](readme_examples/8_cylinder_mst.png "Cylinders along MST ")  | ![alt text](readme_examples/8a_cylinder_mst.png "Cylinders along MST ")     |
| Single QSM   | ![alt text](readme_examples/9_single_qsm.png "Single QSM")  | ![alt text](readme_examples/9a_single_qsm.png "Single QSM")     |
| Branches QSM   | ![alt text](readme_examples/10_branches_qsm.png "Branches QSM")  | ![alt text](readme_examples/10a_branches_qsm.png "Branches QSM")     |

## Running script

Window (WSL) issue running open3d viewer locally on windows

```
export XDG_SESSION_TYPE=x11
