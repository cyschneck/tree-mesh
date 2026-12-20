import numpy as np
import open3d as o3d
from scipy.spatial import Delaunay

# Construct unidirectional spatial graph connecting the nearby points across the point cloud into Delaunay triangles

def triangle_mesh(pcd):
	print(f"Preforming triangulation on {len(np.asarray(pcd.points))} points")
	pcd_points = np.asarray(pcd.points)
	points = np.copy(pcd_points)

	# remove duplicate or near-duplicate points
	## Round to 8 decimal places precision and take unique rows
	_, unique_idx = np.unique(np.round(points, decimals=8), axis=0, return_index=True)
	cleaned_points = points[np.sort(unique_idx)]

	del_triangles = Delaunay(cleaned_points)

	# extract triangle faces from (N, 4) 3d tetrahedra indices (each tetrahedron has 4 triangle faces)
	faces = np.vstack([
		del_triangles.simplices[:, [0, 1, 2]],
		del_triangles.simplices[:, [0, 1, 3]],
		del_triangles.simplices[:, [0, 2, 3]],
		del_triangles.simplices[:, [1, 2, 3]],
	])

	# sort indices and remove duplicates for internal faces
	faces = np.sort(faces, axis=1)
	unique_faces = np.unique(faces, axis=0)

	# create Open3D triangle mesh
	mesh = o3d.geometry.TriangleMesh()
	mesh.vertices = o3d.utility.Vector3dVector(cleaned_points)
	mesh.triangles = o3d.utility.Vector3iVector(unique_faces)
	mesh.compute_vertex_normals()

	return mesh
