import numpy as np
import open3d as o3d
from scipy.sparse import csr_matrix
from scipy.sparse import csgraph

'''
	Construct minimumn spanning tree skeleton which traces every branch tip back to the trunk's base
'''

def raw_mst(delaunay_triangles: o3d.geometry.TriangleMesh):
	"""Compute Raw/Starting Minimumn Spanning Tree from triangle mesh
		Extract tree from 3D delaunay triangulation mesh starting at lowest z-coordinate vertex weights based on Euclidean edge weights
		Algorithm builds from the lowest root vertext to built shortest path tree

	Input:
		TriangleMesh: (vertices, triangles) Open3D array of 3D coordinates of mean-shifted point cloud
	Output:
		mst_lines: (points, lines) Open3D LineSet representing the MST
		mst_tree: (N, N) Compressed sparse row containing only edges belonging to MST with weights
	"""
	print(f"[Raw MST] Compute Raw Minimum Spanning Tree")

	# convert triangle mesh to numpy array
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
	mst_tree = csgraph.minimum_spanning_tree(graph)
	mst_coo = mst_tree.tocoo()
	tree_edges = np.column_stack((mst_coo.row, mst_coo.col))
	print(f"[Raw MST] MST Tree nodes (vertices) = {mst_tree.shape[0]}")

	# convert tree edges to lines (to view)
	mst_lines = o3d.geometry.LineSet()
	mst_lines.points = o3d.utility.Vector3dVector(vertices)
	mst_lines.lines = o3d.utility.Vector2iVector(tree_edges)
	print(f"[Raw MST] Tree LineSet (points, lines) = {len(mst_lines.points)}, {len(mst_lines.lines)}")

	return mst_lines, mst_tree

def prune_mst(delaunay_triangles, mst_lines, mst_csr,
				min_subtree_length = 0.2,
				iterations = 3):
	"""Iteratively prune subtrees to remove noisy leaf clusters and preserve main trunk and primary branches (AdTree)

	Input:
		delaunay_triangles: (vertices, triangles) open3d array of 3D coordinates of mean-shifted point cloud
		mst_lines: (points, lines) Open3D LineSet representing the MST
		mst_csr: (N, N) Compressed sparse row containing only edges belonging to MST with weights
		min_subtree_length: 
		iterations: 
	Output:
		pruned_lines: (points, lines) Open3D LineSet representing the pruned MST
	"""
	print(f"[Prune MST] Prune raw minimum spanning tree")

	# TODO: determine optimal subtree length

	# convert triangle mesh to numpy
	vertices = np.asarray(delaunay_triangles.vertices)
	triangles = np.asarray(delaunay_triangles.triangles)
	num_vertices = len(vertices)
	
	# find lowest root vertex index
	root_index = int(np.argmin(vertices[:, 2]))
	print(f"[Prune MST] Lowest root vertex index: {root_index} at Z = {vertices[root_index, 2]:02f}")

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

	# Iterative prune subtrees based on importance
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
			# if all of the vertices that remain are above threshold
			print(f"[Prune MST] Converged early at iteration {step + 1}.")
			break

		active[to_prune] = False
		print(f"[Prune MST] Iteration {step + 1}: Pruned {np.sum(to_prune):,} vertices")
		# print(f"[Prune MST] Remaining: {np.sum(active):,}")

	# extract surviving directed edges (parent -> child) and final importance scores
	surviving_children = np.where(active & (np.arange(num_vertices) != root_index))[0]
	surviving_parents = predecessors[surviving_children]
	pruned_edges = np.column_stack((surviving_parents, surviving_children))

	edge_scores = parent_edge_len[surviving_children] + vertex_importance[surviving_children]

	# convert to Open3D LineSet for visualization
	pruned_lines = o3d.geometry.LineSet()
	pruned_lines.points = o3d.utility.Vector3dVector(vertices)
	pruned_lines.lines = o3d.utility.Vector2iVector(pruned_edges)

	print(f"[Prune MST] Final vertices in pruned MST {len(pruned_lines.lines)} vs. starting {len(mst_lines.lines)} ")

	return pruned_lines

def smooth_mst(pruned_lines, merge_length_threshold=0.55):
	"""Iteratively merge adjacent vertices where the Euclidean distance falls below a certain threshold to smooth lines

	Input:
		pruned_lines: (points, lines) Open3D LineSet representing the pruned MST
		merge_length_threshold: 
	Output:
		smoothed_mst_lines: (points, lines) Open3D LineSet representing the pruned MST
		new_root: (int) new index for root of tree
	"""
	# TODO: determine optimal merge length threhold
	
	print("[Smooth MST] Iteratively smooth and remove noise from pruned MST")

	# convert LineSet to numpy array
	vertices = np.asarray(pruned_lines.points).copy()
	current_edges = np.asarray(pruned_lines.lines).copy()
	
	# determine the root index of raw MST tree
	root_index = int(np.argmin(vertices[:, 2]))
	pinned_root = root_index

	while len(current_edges) > 0:
		# compute Euclidean lengths for all current line segments
		p1 = vertices[current_edges[:, 0]]
		p2 = vertices[current_edges[:, 1]]
		lengths = np.linalg.norm(p2 - p1, axis=1)

		# stop when line segment hits threshold, break out of while loop
		if np.all(lengths >= merge_length_threshold):
			break

		# 'greedily' match disjoint short edges in this pass (shortest first)
		short_indices = np.where(lengths < merge_length_threshold)[0]
		short_indices = short_indices[np.argsort(lengths[short_indices])]

		num_verts = len(vertices)
		remap = np.arange(num_verts)
		merged_this_pass = np.zeros(num_verts, dtype=bool)

		for idx in short_indices:
			u, v = current_edges[idx]
			if u == v or merged_this_pass[u] or merged_this_pass[v]:
				continue

			# keep pinned_root position anchored if it is one of the endpoints
			if pinned_root is not None and v == pinned_root:
				u, v = v, u

			if pinned_root is not None and u == pinned_root:
				pass
			else:
				vertices[u] = 0.5 * (vertices[u] + vertices[v])

			remap[v] = u
			merged_this_pass[u] = True
			merged_this_pass[v] = True

		# redirect edges to merged vertices and remove collapsed self-loops
		current_edges = remap[current_edges]
		current_edges = current_edges[current_edges[:, 0] != current_edges[:, 1]]

		# Unduplicate edges
		if len(current_edges) > 0:
			current_edges = np.unique(np.sort(current_edges, axis=1), axis=0)

	# Compact the vertex array to drop orphaned vertices and re-index edges cleanly
	if len(current_edges) > 0:
		used_verts, inverse_indices = np.unique(current_edges, return_inverse=True)
		compact_verts = vertices[used_verts]
		compact_edges = inverse_indices.reshape(current_edges.shape)
		if pinned_root is not None and pinned_root in used_verts:
			new_root = int(np.where(used_verts == pinned_root)[0][0])
		else:
			new_root = None
	else:
		# update vertices, edges, and root
		compact_verts = vertices
		compact_edges = current_edges
		new_root = pinned_root

	# Convert smoothed MST to Open3D LineSet
	smoothed_mst_lines = o3d.geometry.LineSet()
	smoothed_mst_lines.points = o3d.utility.Vector3dVector(compact_verts)
	smoothed_mst_lines.lines = o3d.utility.Vector2iVector(compact_edges)
	
	print(f"[Smooth MST] Tree LineSet (points, lines) = {len(smoothed_mst_lines.points)}, {len(smoothed_mst_lines.lines)}")

	return smoothed_mst_lines, new_root

def collapse_single_child_vertices(smoothed_lines, root_index,
									max_angle_deg = 20.0):
	"""Iteratively collapses intermediate degree-2 vertices along straight or gently curving segments whose bend angle is below `max_angle_deg`
		Preserves root, leaf tips (degree 1), branch junctions (degree >= 3), and sharp turns
	
	Input:
		smoothed_mst_lines: (points, lines) Open3D LineSet representing the pruned MST
		new_root: (int) new index for root of tree
		max_angle_deg: (float) Max bending angle preserved
	Output:
		collapsed_mst_lines: (points, lines) Open3D LineSet representing the MST with collapsed single child vertices
		new_root: (int) new index for root of tree
	"""
	
	print("[Single Child Collapse] Collapse Single Child vertices")

	# TODO: calculate max_angle degree
	# max_angle_deg = 0 -> only collapse collinear points
	# max_angle from 10 to 20 -> simplfy gently curving trunk/branches but retians natural forks and sharp angles
	
	# convert lineset to numpy array
	verts = np.asarray(smoothed_lines.points).copy()
	edges = np.asarray(smoothed_lines.lines).copy()
	num_verts = len(verts)
	
	# convert degrees to radians, and assign cosine threshold for curve
	cos_threshold = np.cos(np.deg2rad(max_angle_deg))

	# error catch: if there are no edges, point cloud is a single point
	if len(edges) == 0:
		return line_set, root_index

	# Build adjacency sets for fast O(1) neighbor updates during collapsing
	adj = [set() for _ in range(num_verts)]
	for u, v in edges:
		if u != v:
			adj[u].add(int(v))
			adj[v].add(int(u))

	# Iteratively collapse eligible degree-2 vertices until no more qualify
	changed = True
	while changed:
		changed = False
		for v in range(num_verts):
			if v == root_index or len(adj[v]) != 2:
				continue

			u, w = tuple(adj[v])

			# Vectors along the incoming (u -> v) and outgoing (v -> w) segments
			vec1 = verts[v] - verts[u]
			vec2 = verts[w] - verts[v]

			norm1 = np.linalg.norm(vec1)
			norm2 = np.linalg.norm(vec2)
			if norm1 == 0.0 or norm2 == 0.0:
				continue

			# Cosine of the deflection angle between (u -> v) and (v -> w)
			# 1.0 = perfectly straight (0 deg); decreases as the bend gets sharper
			cos_angle = np.dot(vec1, vec2) / (norm1 * norm2)

			if cos_angle >= cos_threshold:
				# Bypass vertex v by connecting u directly to w
				adj[v].clear()
				adj[u].discard(v)
				adj[w].discard(v)

				if u != w:
					adj[u].add(w)
					adj[w].add(u)

				changed = True

	# Reconstruct undirected edge list from remaining adjacency sets
	new_edges = []
	for u in range(num_verts):
		for w in adj[u]:
			if u < w:
				new_edges.append([u, w])

	# edge case capture: if there are no edges in updated MST, return empty linset with no root
	if len(new_edges) == 0:
		empty_ls = o3d.geometry.LineSet()
		return empty_ls, None

	new_edges = np.array(new_edges, dtype=np.int32)

	# compact vertex array to remove collapsed vertices and re-index cleanly
	used_verts, inverse_indices = np.unique(new_edges, return_inverse=True)
	compact_verts = verts[used_verts]
	compact_edges = inverse_indices.reshape(new_edges.shape)

	# update position of root index
	if root_index is not None and root_index in used_verts:
		new_root = int(np.where(used_verts == root_index)[0][0])
	else:
		new_root = None

	# Convert simplifed MST to Open3D LineSet
	collapsed_mst_lines = o3d.geometry.LineSet()
	collapsed_mst_lines.points = o3d.utility.Vector3dVector(compact_verts)
	collapsed_mst_lines.lines = o3d.utility.Vector2iVector(compact_edges)

	print(f"[Single Child Collapse] Tree LineSet (points, lines) = {len(collapsed_mst_lines.points)}, {len(collapsed_mst_lines.lines)}")

	return collapsed_mst_lines, new_root
