import numpy as np
import open3d as o3d
from scipy.sparse import csr_matrix
from scipy.sparse import csgraph

# Construct skeleton which traces every branch tip back to the trunk's base

def compute_raw_mst(delaunay_triangles: o3d.geometry.TriangleMesh):
	print("Compute raw minimum spanning tree")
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

	# Build symmetric sparse adjacency matrix to search through
	num_vertices = len(vertices)
	graph = csr_matrix(
		(weights, (unique_edges[:, 0], unique_edges[:, 1])),
		shape=(num_vertices, num_vertices)
	)

	# compute MST
	mst_csr = csgraph.minimum_spanning_tree(graph)
	mst_coo = mst_csr.tocoo()
	tree_edges = np.column_stack((mst_coo.row, mst_coo.col))
	
	# convert tree edges to lines (to view)
	mst_lines = o3d.geometry.LineSet()
	mst_lines.points = o3d.utility.Vector3dVector(vertices)
	mst_lines.lines = o3d.utility.Vector2iVector(tree_edges)

	return mst_lines, mst_csr

def prune_mst(delaunay_triangles, mst_lines, mst_csr,
				min_subtree_length = 0.2,
				iterations = 3):
	# iteratively prune subtrees to remove noisy leaf clusters and preserve main trunk and primary branches (AdTree)
	print("Prune MST")

	# TODO: determine opimtal subtree length

	# convert triangle mesh to numpy
	vertices = np.asarray(delaunay_triangles.vertices)
	triangles = np.asarray(delaunay_triangles.triangles)
	num_vertices = len(vertices)
	
	# find lowest root vertex index
	root_index = int(np.argmin(vertices[:, 2]))
	print(f"Lowest root vertex index: {root_index} at Z = {vertices[root_index, 2]}")

	# orient MST from the lowest root vertex for breadth-first search
	bfs_order, predecessors = csgraph.breadth_first_order(
			csgraph=mst_csr,
			i_start=root_index,
			directed=False,
			return_predecessors=True
		)

	# Precompute Euclidean length from every node to its parent
	valid = predecessors >= 0
	parent_edge_len = np.zeros(num_vertices, dtype=np.float64)
	parent_edge_len[valid] = np.linalg.norm(
		vertices[valid] - vertices[predecessors[valid]], axis=1
	)

	# track active nodes reachable from root
	active = np.zeros(num_vertices, dtype=bool)
	active[bfs_order] = True

	# iterative Subtree Importance Pruning
	for step in range(iterations):
		vertex_importance = np.zeros(num_vertices, dtype=np.float64)

		# Bottom-up pass (reverse BFS order ensures children are processed before parents)
		for u in bfs_order[::-1]:
			if not active[u] or u == root_index:
				continue
			p = predecessors[u]
			if p >= 0 and active[p]:
				edge_importance = parent_edge_len[u] + vertex_importance[u]
				vertex_importance[p] += edge_importance

		# Prune vertices below the threshold while preserving the root
		to_prune = active & (np.arange(num_vertices) != root_index) & (vertex_importance < min_subtree_length)

		if not np.any(to_prune):
			print(f"Converged early at iteration {step + 1}.")
			break

		active[to_prune] = False
		print(f"Iteration {step + 1}: Pruned {np.sum(to_prune):,} vertices | Remaining: {np.sum(active):,}")

	# extract surviving directed edges (parent -> child) and final importance scores
	surviving_children = np.where(active & (np.arange(num_vertices) != root_index))[0]
	surviving_parents = predecessors[surviving_children]
	pruned_edges = np.column_stack((surviving_parents, surviving_children))

	edge_scores = parent_edge_len[surviving_children] + vertex_importance[surviving_children]

	# Open3D LineSet for visualization
	pruned_lines = o3d.geometry.LineSet()
	pruned_lines.points = o3d.utility.Vector3dVector(vertices)
	pruned_lines.lines = o3d.utility.Vector2iVector(pruned_edges)

	print(f"Pruned MST starting: {len(mst_lines.lines)} vs. ending: {len(pruned_lines.lines)}")

	return pruned_lines

