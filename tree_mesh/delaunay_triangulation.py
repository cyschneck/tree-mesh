import numpy as np
import open3d as o3d
import scipy

'''
	Construct unidirectional spatial graph connecting the nearby points across the point cloud into 3D Delaunay triangles
'''

def delaunay_triangle_mesh(pcd, tolerance_decimals=8):
	"""Compute 3D Delaunay Triangules for Open3D triangle mesh

	Input:
		points: (N, 3) open3d array of 3D coordinates of raw point cloud
		tolerance_decimals: round to x decimals for tolerance of mesh
	Output:
		TriangleMesh: (vertices, triangles) open3d array of 3D coordinates of mean-shifted point cloud
	"""
	print(f"[Delaunay Triangulation] Calculating 3D Delaunay Triangulation")
	print(f"[Delaunay Triangulation] Computing triangulation on {len(np.asarray(pcd.points))} points")
	
	# convert point cloud data into numpy array
	pcd_points = np.asarray(pcd.points)
	points = np.copy(pcd_points)

	# remove duplicate or near-duplicate points, rounded to tolerance of decimal points precision to find unique rows
	_, unique_idx = np.unique(np.round(points, decimals=tolerance_decimals), axis=0, return_index=True)
	cleaned_points = points[np.sort(unique_idx)]

	# calculate delaunary triangulation
	del_triangles = scipy.spatial.Delaunay(cleaned_points)

	# extract triangle faces from (N, 4) 3D tetrahedra indices (each tetrahedron has 4 triangle faces)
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
	triangle_mesh = o3d.geometry.TriangleMesh()
	triangle_mesh.vertices = o3d.utility.Vector3dVector(cleaned_points)
	triangle_mesh.triangles = o3d.utility.Vector3iVector(unique_faces)
	triangle_mesh.compute_vertex_normals()
	print(f"[Delaunay Triangulation] Vertices = {len(triangle_mesh.vertices)}, Triangles = {len(triangle_mesh.triangles)}")

	return triangle_mesh
