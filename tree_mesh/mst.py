import numpy as np
import open3d as o3d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

def comptue_mst(delaunay_triangles: o3d.geometry.TriangleMesh):
	print("Compute minimum spanning tree")
	# extraact tree from 3D delaunay triangulation mesh starting at lowest z-coordinate vertex
	# weights based on Eculidean edge weights
	# Algorithm builds from the lowest root vertext to built shortest path tree

	# convert triangle mesh to numpy
	vertices = np.asarray(delaunay_triangles.vertices)
	triangles = np.asarray(delaunay_triangles.triangles)

	# Extract all edges from the triangles
	edges = np.vstack([
		triangles[:, [0, 1]],
		triangles[:, [1, 2]],
		triangles[:, [2, 0]]
	])

	# Sort vertex indices within each edge and remove duplicates
	edges = np.sort(edges, axis=1)
	unique_edges = np.unique(edges, axis=0)

	# calculate Euclidean distance for each edge
	p1 = vertices[unique_edges[:, 0]]
	p2 = vertices[unique_edges[:, 1]]
	weights = np.linalg.norm(p2 - p1, axis=1) # distances

	# find lowest root vertex index
	#root_index = int(np.argmin(vertices[:, 2]))
	#print(f"Lowest root vertex index: {root_index} at Z = {vertices[root_index, 2]}")

	# Build symmetric sparse adjacency matrix to search through
	num_vertices = len(vertices)
	graph = csr_matrix(
		(weights, (unique_edges[:, 0], unique_edges[:, 1])),
		shape=(num_vertices, num_vertices)
	)

	# compute MST
	mst_coo = minimum_spanning_tree(graph).tocoo()
	tree_edges = np.column_stack((mst_coo.row, mst_coo.col))
	
	# convert tree edges to lines (to view)
	lines_mesh = o3d.geometry.LineSet()
	lines_mesh.points = o3d.utility.Vector3dVector(vertices)
	lines_mesh.lines = o3d.utility.Vector2iVector(tree_edges)

	return lines_mesh
