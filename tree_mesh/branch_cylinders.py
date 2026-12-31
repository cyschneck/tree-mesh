import numpy as np
import open3d as o3d
import scipy
from collections import deque

'''
	Construct Quantitative Structure Model (QSM) for branches via cylinders from Open3D point cloud and MST LineSet data
'''

'''
	Part One: Construct complete QSM from MST
'''
######## start of reconstruct_qsm_from_mst()

def reconstruct_qsm_from_mst(
		pcd: o3d.geometry.PointCloud,
		mst_lineset: o3d.geometry.LineSet,
		max_trunk_radius: float = 0.5,
		da_vinci_exponent: float = 2.2,
		allometric_weight: float = 0.6
	):
	"""Reconstructs a complete Quantitative Structure Model (QSM) from an Open3D PointCloud and an MST LineSet
	
	Input:
		pcd: 
		mst_lines: (points, lines) Open3D LineSet representing the final MST with collapsed single child vertices
		max_trunk_radius: (float) Max expected size for trunk measured at the base of the trunk (meters) (example: Scot's Pine can reach 0.85 m)
		da_vinci_exponent: (float) Pipe-model exponent (Δ or α), denotes how the cross-sectional area is conserved as each parent branch splits to smaller child branches (typically 1.8 to 2.5)
		allometric_weight: (float) allometric weight regularization strength (λ) against LiDAR noise/occlusion
	Output:
		cylinders_attr: List of dicts with geometry & volume per segment
		combined_mesh: Merged Open3D TriangleMesh of the reconstructed tree
	"""
	print(f"[Cylinders along MST] Reconstructing QSM from {len(pcd.points)} pcd points")
	
	# TODO: expose max_trunk_radius
	# TODO: determine/expose da_vinci_exponent
	## < 2.0 = child branches have a smaller combined area than the parent
	##   2.0 = exact conservation of the classic da Vinci rule (same cross-sectional area, balanced, natural proprotions of mature deciduous trees)
	## > 2.0 = child branches have a larger combined area than the parent, produces thicker, heavy upper limbs and a dense spreading canopy (e.g. oaks)
	# TODO: determine/expose allometric_weight
	## TODO: set up tuning workflow from reference trees
	## Clean TLS: 0.05 to 0.25
	## Noisy ALS: 0.3 to 1.0+
	## TODO: investigate inverse variance weighting (sets λ proportional to the ratio of sensor measurement noise variance to natural biological allometric variance
	## λ decreases as local point density increases
	## λ increases (x2 to x5) for canopy occlusion for understory trees and lower steams where beam occlusion causes geometric uncertainity
	## Range between 0.1 and 0.5 = smoothes out radial noise and bridges stem gaps, while keeping natural tree bends
	### Requires species/stand specific allometric measurements
	## Over 2, forces tree to exact average allometric curves (ignores LiDAR geometry), which can suppress biology (e.g. broken branches)

	# convert point cloud to numpy array
	pcd_points = np.asarray(pcd.points)
	
	# convert points into k nearest-neighbors lookup tree
	kdtree = scipy.spatial.KDTree(pcd_points)

	# build directed BFS tree
	nodes, bfs_order, parent_map, children_map = build_directed_tree(mst_lineset)

	# Precompute subtree path lengths for proportional Da Vinci splitting at forks
	subtree_len = {i: 0.0 for i in range(len(nodes))} # track length of subtrees
	for u in reversed(bfs_order):
		for v in children_map[u]:
			edge_l = np.linalg.norm(nodes[v] - nodes[u])
			subtree_len[u] += edge_l + subtree_len[v]

	# initalize information for cylinders/mesh
	node_top_radius = {}
	cylinders_attr = []
	combined_mesh = o3d.geometry.TriangleMesh()

	# iterate through tree, in BFS order from top down over the internal (non-leaf) nodes, skipping any leaf nodes without children
	for u in bfs_order:
		children = children_map[u] # checks for children
		
		# only runs check on parent nodes
		if not children:  # skips leaf nodes (nodes with no children)
			continue

		# Determine expected radii for outgoing child edges using Da Vinci's Rule
		# r_parent^k = sum(r_child_i^k), weighted by child subtree length
		# Propgates branch thickness radii from parent node to children branches based on Da Vinci Rule
		if u in node_top_radius:
			r_parent = node_top_radius[u]
			child_weights = []
			for v in children:
				w = np.linalg.norm(nodes[v] - nodes[u]) + subtree_len[v] # calculate total structural load (weight) by adding Eucildean length to segment from u to v and then propogating down the total length to subsequenct branches
				child_weights.append(max(w, 1e-4)) # append weight (min weight set to 1e-4 to avoid division by zero)
			total_w = sum(child_weights) # calculate the total weight of the branch with all downstream branches
			expected_radii = [
				r_parent * ((w / total_w) ** (1.0 / da_vinci_exponent)) # w/total w = child branche's proportional share to total downstream branch length, and applies scaling to compute each child's adius
				for w in child_weights
			]
		else:
			# Root node: unconstrained initial trunk fit bounded by max_trunk_radius
			expected_radii = [None] * len(children)

		# calculate cylidner attributes for each branch
		for v, exp_r in zip(children, expected_radii):
			# iterates over each child node (v) with the associated radius (defaults to None)
			
			# define 3D line segment (edge) for a branch starting at parent u and ending at child v
			p_start = nodes[u] 
			p_end = nodes[v]
			
			# set maximum radial search distance around the start -> end segement

			# calculate radius with buffer
			if exp_r is not None:
				# for a known radius, multiply by the buffer of 80%
				# TODO: expose buffer
				search_rad = (exp_r * 1.8)
			else:
				# else, default to maximum for trunk
				search_rad = max_trunk_radius

			# determine points within a cylindrical bounding volume around an MST edge
			seg_pts = extract_segment_points(pcd_points, kdtree, p_start, p_end, search_rad)
			
			# calculate poistions for the generalized cylinder/frustum
			p0_fit, p1_fit, base_radius, radius_top = fit_generalized_cylinder(
				seg_pts,
				p_start,
				p_end,
				expected_r_base=exp_r,
				allometric_weight=allometric_weight
			)

			# assign the radius at the tip of the parent segement (u) as the starting radius for the child node (v)
			node_top_radius[v] = radius_top

			# calculate the 3D geometric volume of the fitted frustum using the endpoints and optimized radii
			length = np.linalg.norm(p1_fit - p0_fit) # calculate the height of the frustum
			volume = (np.pi * length / 3.0) * (base_radius**2 + base_radius * radius_top + radius_top**2) # calculate the frustum's volume

			# track each cylinder's attributes
			cylinders_attr.append({
									"parent_node": u,
									"child_node": v,
									"p_start": p0_fit,
									"p_end": p1_fit,
									"r_base": base_radius,
									"r_top": radius_top,
									"length": length,
									"volume": volume
								})
		
		# compute the 3D triangle mesh of the frustum segment (from start -> end) and merge into a single combined mesh for the full reconstructed tree QSM
		combined_mesh += create_frustum_mesh(p0_fit, p1_fit, base_radius, radius_top)
	
	return cylinders_attr, combined_mesh

def build_directed_tree(lineset: o3d.geometry.LineSet, root_idx: int = None):
	"""Internal function
		Orients an undirected MST LineSet into a directed parent-to-child tree starting from the lowest Z-coordinate node (root)
	
	Input:
		mst_lines: (points, lines) Open3D LineSet representing the final MST with collapsed single child vertices
		root_idx: (int) Index of root node
	Output:
		nodes: (np.ndarray) array of LineSet points of tree
		bfs_order: (list) list of breadth-first search order for nodes visted in sequence, beginning with the starting node
		parent_map: (dict) dictionary map of each node to the node that is discovered it (next node -> current node), walking backward through dictionary from any target node will reconstruct the shortest unweighted path back to the root
		children_map: (dict) dictionary map of each node to the list of nodes it directly discvoered (current node -> [child 1, child 2, etc...], which can be used to turn the graph into a directed BFS tree without cross/back edges
	
	"""

	# convert linset to numpy arrays of nodes and edges
	nodes = np.asarray(lineset.points)
	edges = np.asarray(lineset.lines)

	# if root node is not passed, assume root index is the smallest node value
	if root_idx is None:
		root_idx = int(np.argmin(nodes[:, 2]))

	# set up adjacenecy list representation of the unidirected graph
	adj = {i: [] for i in range(len(nodes))}
	for u, v in edges:
		adj[u].append(v)
		adj[v].append(u)

	# set up empty outputs
	parent_map = {root_idx: None}
	children_map = {i: [] for i in range(len(nodes))}
	bfs_order = []

	# set up queue, remove root index and track
	queue = deque([root_idx])
	visited = {root_idx}

	# iterate through undirected graph and build map of parent/child nodes
	while queue:
		curr = queue.popleft()
		bfs_order.append(curr)
		for nxt in adj[curr]:
			if nxt not in visited:
				visited.add(nxt)
				parent_map[nxt] = curr
				children_map[curr].append(nxt)
				queue.append(nxt)

	return nodes, bfs_order, parent_map, children_map

def extract_segment_points(pcd_points: np.ndarray,
							kdtree: scipy.spatial.KDTree,
							p_start: np.ndarray,
							p_end: np.ndarray,
							search_radius: float
						) -> np.ndarray:
	"""Internal function
		Extracts points within a cylindrical bounding volume around an MST edge
	
	Input:
		pcd_points: (np.ndarray) array of point cloud points
		kdtree: (scipy.spatial.KDTree) scipy.spatial.KDTree from pcd_points
		p_start: (np.ndarray) coordinates xyz of starting point on parent u (nodes[u])
		p_end: (np.ndarray) coordinates xyz of ending point on child v (nodes[v])
		search_radius: (float) 
	Output:
		seg_pts: (np.ndarray)
	"""
	
	# compute the directional vector as a 3D displacement vector point from parent node (p_start) to child node (p_end)
	seg_vec = p_end - p_start
	# compute the Euclidean length of branch segement from p_start to p_end
	seg_len = np.linalg.norm(seg_vec)
	
	# error catch: set default if length is too small and will create division by zero errors (return a 3D array with empty values) if points are too close or overalpping
	if seg_len < 1e-6:
		return np.empty((0, 3))

	# normalize unit direction vector
	axis = seg_vec / seg_len
	
	# calculate the midpoint along the segment from parent to child
	midpoint = 0.5 * (p_start + p_end)

	# Spherical broad-phase query to find all point cloud indices which lie within the branch's search cylinder
	sphere_rad = 0.5 * seg_len + search_radius # compute the radius of the bounding sphere centered at the segment's midpoint which the cylidner will enclose (rounded caps along the endpoints)
	candidate_idx = kdtree.query_ball_point(midpoint, sphere_rad) # query spatial index (O(logN + k)) to return index points within the sphere
	if not candidate_idx: # error catch: if none found, return an empty 3D array
		return np.empty((0, 3))

	# collect all canidate points positions from point cloud
	candidates = pcd_points[candidate_idx] # slice out candidate points
	rel = candidates - p_start # shift points to local coordinate system, centered at p_pstart

	# Project each candidate point onto the branch axis (t) to create a boolean mask (in_length)
	t = rel @ axis # compute dot product between the rel array and the unit vector
	in_length = (t >= 0.0) & (t <= seg_len) # create boolean mask of values for points within the flat endcaps of the cylinder to trim away the extra caps that are included by the kdtree.query_ball_point() function

	# Compute the radial/perpendicular distance from each longitudinally valid point to the branch's centerline to filter down to only the points within the cylinder
	perp = rel[in_length] - np.outer(t[in_length], axis) # decompose the filtered displacement vector to keep the vector strictly perpendicular from the centerline out to the point
	radial_dist = np.linalg.norm(perp, axis=1) # compute the Euclidean length of each perpendicular vector to determine the exact radial distance from the cylinder's axis
	
	# calculate the 3D points inisde the finite cylinder (defined from p_start -> p_end) based on the radial threshold
	seg_pts = candidates[in_length][radial_dist <= search_radius]

	return seg_pts


def fit_generalized_cylinder(points: np.ndarray,
							p_start: np.ndarray,
							p_end: np.ndarray,
							expected_r_base: float = None,
							allometric_weight: float = 0.6,
							taper_prior: float = 0.95
						):
	"""Internal function
		Fits a tapered generalized cylinder (frustum) along an MST segment using
		distance-weighted non-linear least squares with allometric constraints
		
		Turns a line into a cylinder/frustum (i.e. branch)
	
	Input:
		points: (np.ndarray) array of point cloud points
		p_start: (np.ndarray) coordinates xyz of starting point on parent u (nodes[u])
		p_end: (np.ndarray) coordinates xyz of ending point on child v (nodes[v])
		expected_r_base: (float) 
		allometric_weight: (float) 
		taper_prior: (float) constant taper ratio (typically between 0.85 and 0.95), default = 0.95
	Output:
		base_endpoint: (np.ndarray) refined 3D base endpoint of the frustum
		tip_endpoint: (np.ndarray) refined 3D tip endpoint of the frustum
		base_radius_opt: (float) fitted radius of the base (start)
		top_radius_opt: (loat) fitted radius of the top (end)
	"""
	
	# compute the directional vector as a 3D displacement vector point from parent node (p_start) to child node (p_end)
	seg_vec = p_end - p_start
	
	# compute the Euclidean length of branch segement from p_start to p_end
	seg_len = np.linalg.norm(seg_vec)
	
	# calculate the initital unit direction vector of the frustum's centerline
	axis_init = seg_vec / max(seg_len, 1e-8) # error catch: min possible = 1e-8 to avoid divide by zero

	# Fallback if point cloud is too sparse/occluded with fewer than 8 points around any one twig to avoid costly optimization
	if len(points) < 8:
		# a stable 3D tapered cyldiner needs about 6 points (with the start/end offsets, base, top radii)
		# to avoid overfitting to noise with least-squares
		if expected_r_base is not None:
			base_radius = expected_r_base # set base radius to the da Vinci allometric prediction from the parent branch
		else:
			# with no parent radius, default to 0.005 m (5 mm) for a typical fine-twig radius
			# TODO: expose as species specific value
			base_radius =  0.005
		
		# apply constant taper ratio to have the cylinder naturally narrow towards the tip instead of staying completetly cylinderical
		# TODO: revist if this behavior is as expected or if should expose
		top_radius = base_radius * taper_prior
		
		# return original MST endpoints (p_start and p_end) since not enough points to refine/define, along with the centerline and top radius
		return p_start, p_end, base_radius, top_radius

	# Initial radial distance from MST edge to set up the initial radius guess
	rel = points - p_start # shift extracted segment points into the local coordinate relative to the p_start
	t_proj = np.clip((rel @ axis_init) / seg_len, 0.0, 1.0) # compute the noramlized longitudinal coordinate clipped along [0,1] along the segment where 0 = p_start and 1 = p_end
	perp_dists = np.linalg.norm(rel - np.outer(rel @ axis_init, axis_init), axis=1) # compute the point's initial radial distance from the unrefined centerlien (axis_init)

	# estimate the initial branch radius
	initial_radius = np.median(perp_dists) # set inital guess to the median of the perpendicular distances (mean can lead to outliers)
	if expected_r_base is not None:
		# clamp inital guess between 40% and 115% of the da Vinci predicted radius
		# lower bound of 40% prevents from assuming a small branch when it could just be occluded
		# upper bound of 115% prevents from assuming a large branch when it is just folidage or noise, but also allows from branches to swell to have collars
		initial_radius = np.clip(initial_radius, expected_r_base * 0.4, expected_r_base * 1.15)

	# compute the Gaussian (Welsch) distance weight for each point to down-weight outliers (i.e. foliage)
	residuals_init = np.abs(perp_dists - initial_radius) # calculate how much a point deviates from the inital surface guess (close points have a residual near 0)
	sigma = max(np.median(residuals_init) * 1.4826, 0.003) # estimate the robust noise scale using the MAD (Median Absolute Deviation) by multiplying the median residual by 1.4826 to match the MAD to the normal Gaussian distribution without being distorted by extreme outliers, then clamp to 3mm to prevent from collapsing to zero to avoid division by zero errors
	weights = np.exp(-0.5 * (residuals_init / sigma) ** 2) # apply the Guassian kernel

	# initialize a guess vector for the non-linear least-squares optimizer by combining the 3D centerline translation offset with the base/top of the frustum radii
	# Optimize [offset_x, offset_y, offset_z, base_radius, top_radius]
	# Keeps endpoints anchored to MST topology while allowing small radial shifts
	x0 = np.array([0.0, 0.0, 0.0, initial_radius, initial_radius * taper_prior])
	
	# calculate the upper radius maximum cap
	if expected_r_base is not None:
		# for a known radius, cap the max at 120% of the da Vinci predicted radius from the parent branch to avoid outliers inflating branch sizes
		# TODO: research realistic expectation, potentially expose
		max_radius = expected_r_base * 1.2
	else:
		# for a root or a trunk, set a max as 120% around the observed points
		max_radius = np.max(perp_dists) * 1.2
	
	# set lower bounds
	# [0:3]: bound along the centerline by -5 cm to restrict xyz to within 5 cm of the original MST skeleton
	# [3]  : lower bound of base radius of 1.5 mm to prevent radii from collapsing to zero or becoming negative
	# [4]  : lower bound of top radius of 1.5 mm to prevent radii from collapsing to zero or becoming negative
	lower = [-0.05, -0.05, -0.05, 0.0015, 0.0015]
	
	# set upper bounds
	# [0:3]: bound along the centerline by +5 cm to restrict xyz to within 5 cm of the original MST skeleton to form a symmetric box around skeleton
	# [3]  : upper bound of base radius to set to new max, but never less than 5 mm
	# [4]  : upper bound of top radius to set to new max, but never less than 5 mm
	upper = [0.05, 0.05, 0.05, max(max_radius, 0.005), max(max_radius, 0.005)]

	def residuals(params):
		# calculate how well the candidate frustum fits the LiDAR points within the regulairzation parameters (skeleton, natural taper, and da Vinci allometry)
		# returns:
		#	geom_res: (N) weighted radial surface errors for each point along the segment
		#	anchor_res: (3) 3D skeleton anchoring penalty which keeps the shifted centerline near the original MST edge
		#	taper_res: (1) scalar taper regualization penalty to keep the radius of the tip proportionally more narrow than the base
		# input/residual parameters
		offset = params[:3]
		r_base, r_top = params[3], params[4]

		shifted_rel = rel - offset # translate segment's centerline based on the offset
		along = shifted_rel @ axis_init # compute each point's disgned distance along the axis
		u = np.clip(along / seg_len, 0.0, 1.0) # noramalize to ensure not extrapolating beyond the radius base and top

		radial_dist = np.linalg.norm(shifted_rel - np.outer(along, axis_init), axis=1) # calculate the perpendicular distance to the shifted centerline
		r_interp = (1.0 - u) * r_base + u * r_top # linearly interpolate expected surface radius of the frustum to each point's normalized position

		# computet the weighed signed radial residual for each point to minimize distance weighted function
		geom_res = np.sqrt(weights) * (radial_dist - r_interp)

		# Regularizers: anchor to MST skeleton, enforce taper, apply allometric prior
		anchor_res = 2.0 * offset
		taper_res = np.array([1.5 * (r_top - taper_prior * r_base)])

		if expected_r_base is not None:
			# if expected radius of the base exists, apply a soft allometric prior penalty to pull the base of the radius towards the parent-predicted radius if the parent is available
			allo_res = np.array([
				allometric_weight * np.sqrt(len(points)) * (r_base - expected_r_base)
			])
			return np.concatenate([geom_res, anchor_res, taper_res, allo_res])

		return np.concatenate([geom_res, anchor_res, taper_res])

	# fit a bounded non-linear least-sqaures optimization to fit a frustum parameter (x0) within lower and upper limits
	# set inlier/outlier soft threshold to 1 cm (0.01 m)
	res = scipy.optimize.least_squares(residuals, x0, bounds=(lower, upper), loss="soft_l1", f_scale=0.01)

	# collect optimized frustum parameters from the solver after it is has converged
	offset_opt = res.x[:3] # offset for XYZ
	base_radius_opt = float(res.x[3]) # fitted base radius at the p_start
	top_radius_opt = float(res.x[4]) # fitted top radius at p_end (which will be passed to child branches as their own expected_radii)
	
	# refined frustum points
	base_endpoint = p_start + offset_opt # base endpoint of the frustum
	tip_endpoint = p_end + offset_opt # tip endpoint 

	return base_endpoint, tip_endpoint, base_radius_opt, top_radius_opt

def create_frustum_mesh(p_start: np.ndarray,
						p_end: np.ndarray,
						base_radius: float,
						top_radius: float,
						resolution: int = 16,
					) -> o3d.geometry.TriangleMesh:
	"""Internal function
		Constructs a watertight tapered cylinder (frustum) mesh between p_start and p_end
	
	Input:
		p_start: (np.ndarray) coordinates xyz of starting point on parent u (nodes[u])
		p_end: (np.ndarray) coordinates xyz of ending point on child v (nodes[v])
		base_radius: (float) fitted radius of the base (start)
		top_radius: (float) fitted radius of the top (end)
		resolution: (int) resolution of cylinder, calculated by evenly spaced steps
	Output:
		mesh: (TriangleMesh) watertight tapered cylinder mesh between a start and an end segment
	"""
	# compute the directional vector as a 3D displacement vector point from parent node (p_start) to child node (p_end)
	seg_vec = p_end - p_start
	
	# compute the Euclidean length of branch segement from p_start to p_end
	seg_len = np.linalg.norm(seg_vec)
	
	# error catch: if segment's length is too small, return empty triangle mesh
	if seg_len < 1e-6:
		return o3d.geometry.TriangleMesh()

	# Build frustum along +Z from z=0 to z=length
	angles = np.linspace(0, 2 * np.pi, resolution, endpoint=False) # create evenly spaced angular steps around the circumference
	cos_a, sin_a = np.cos(angles), np.sin(angles) # calculate the cosine and sine 3D coordinates of each angle up front

	# construct the 3D vertex coordinates for the frustum in the local coordinate system aligned along the +z axis (from z = 0 to z = seg_len)
	bottom_ring = np.column_stack([base_radius * cos_a, base_radius * sin_a, np.zeros(resolution)]) # builds array of points around the base radius 
	top_ring = np.column_stack([top_radius * cos_a, top_radius * sin_a, np.full(resolution, seg_len)]) # build array of points around the top radius
	vertices = np.vstack([bottom_ring, top_ring]) # stack bottom/top rings into a single vertex

	# stitch together the bottom and top rings into a closed cylinder side wall by splitting each quad face into two counter-clockwise (outward facing) triangles
	triangles = []
	for i in range(resolution): 
		nxt = (i + 1) % resolution # wraps the last index back into index 0 so there is no open vertical seam
		b0, b1 = i, nxt # grab two adjacent vertex indices on the bottom ring
		t0, t1 = i + resolution, nxt + resolution # grab two cooresponding adjacent vertex indies directly above at the top ring
		
		# split the quard along the diagon into two triangles
		triangles.append([b0, b1, t1]) 
		triangles.append([b0, t1, t0])

	# create a mesh of Open3D triangle mesh
	mesh = o3d.geometry.TriangleMesh(
		o3d.utility.Vector3dVector(vertices),
		o3d.utility.Vector3iVector(triangles)
	)

	# Rotate +Z to match segment direction of the frustum with the branch's actual direction vector (direction)
	z_axis = np.array([0.0, 0.0, 1.0]) # local up-axis along the top and bottom ring
	direction = seg_vec / seg_len # target unit direction vector from start to end along segment
	rot_axis = np.cross(z_axis, direction) # determien the rotational axis, by taking the cross product
	norm_rot = np.linalg.norm(rot_axis) # normalize 

	# rotate +z aligned Open3D frustum mesh onto the branch's 3D direction vector around the origin
	if norm_rot > 1e-6: # for general 3D orientation
		rot_axis /= norm_rot
		angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
		R = o3d.geometry.get_rotation_matrix_from_axis_angle(rot_axis * angle)
		mesh.rotate(R, center=(0, 0, 0))
	elif np.dot(z_axis, direction) < 0: # if is exactly downward branch (where [0, 0, -1])
		R = o3d.geometry.get_rotation_matrix_from_axis_angle(np.array([1.0, 0.0, 0.0]) * np.pi)
		mesh.rotate(R, center=(0, 0, 0))
	# else, exactly upward branch ([0, 0, 1]) where the frustum is already aligned so no rotation is needed

	# translate the rotated frustum mesh back in the world origin to the actual starting poistion based on the p_start
	mesh.translate(p_start)
	
	# calculate the surface normal vector for every vertex in the frustum mesh
	mesh.compute_vertex_normals()

	# TODO: paint branches?
	# color=(0.45, 0.28, 0.15)
	# mesh.paint_uniform_color(color)

	return mesh


	
######## end of reconstruct_qsm_from_mst()


def transport_frame(
    u_prev: np.ndarray,
    t_prev: np.ndarray,
    t_next: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parallel-transports an orthonormal frame (u_prev, v_prev) from unit tangent
    t_prev to unit tangent t_next using the minimum-angle rotation (Rodrigues' formula).
    Guarantees zero twist along curves and across branch forks.
    """
    t_prev = t_prev / np.linalg.norm(t_prev)
    t_next = t_next / np.linalg.norm(t_next)

    rot_axis = np.cross(t_prev, t_next)
    sin_theta = np.linalg.norm(rot_axis)
    cos_theta = np.clip(np.dot(t_prev, t_next), -1.0, 1.0)

    if sin_theta < 1e-8:
        # Parallel or anti-parallel tangents
        if cos_theta > 0:
            u_next = u_prev.copy()
        else:
            # 180-degree reversal: reflect across a vector perpendicular to t_prev
            u_next = -u_prev
    else:
        k = rot_axis / sin_theta
        # Rodrigues' rotation formula applied to u_prev
        u_next = (
            u_prev * cos_theta
            + np.cross(k, u_prev) * sin_theta
            + k * np.dot(k, u_prev) * (1.0 - cos_theta)
        )

    # Re-orthogonalize to eliminate floating-point drift over deep branch chains
    u_next = u_next - np.dot(u_next, t_next) * t_next
    u_next /= np.linalg.norm(u_next)
    v_next = np.cross(t_next, u_next)
    v_next /= np.linalg.norm(v_next)

    return u_next, v_next


def ring_from_frame(
    center: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    radius: float,
    resolution: int = 16
) -> np.ndarray:
    """Generates a ring of vertices using an explicit orthonormal frame (u, v)."""
    angles = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
    return (
        center[None, :]
        + radius * (np.cos(angles)[:, None] * u[None, :] + np.sin(angles)[:, None] * v[None, :])
    )


def build_unbroken_qsm_mesh(
    cylinders: list,
    resolution: int = 16,
    color=(0.45, 0.28, 0.15)
) -> o3d.geometry.TriangleMesh:
    """
    Stitches fitted QSM segments into a single unbroken, twist-free TriangleMesh
    using Rotation-Minimizing Frames (parallel transport) along every branch.
    """
    if not cylinders:
        return o3d.geometry.TriangleMesh()

    # 1. Snap shared node positions across connected segments
    node_positions = {}
    node_counts = {}
    children_by_node = {}

    for cyl in cylinders:
        u, v = cyl["parent_node"], cyl["child_node"]
        children_by_node.setdefault(u, []).append(cyl)

        for node_id, pt in [(u, cyl["p_start"]), (v, cyl["p_end"])]:
            if node_id not in node_positions:
                node_positions[node_id] = pt.copy()
                node_counts[node_id] = 1
            else:
                node_positions[node_id] += pt
                node_counts[node_id] += 1

    for node_id in node_positions:
        node_positions[node_id] /= node_counts[node_id]

    all_vertices = []
    all_triangles = []

    # Stores outgoing state at each node:
    # node_state[node_id] = (top_ring_indices, u_frame, t_tangent, r_top)
    node_state = {}

    def add_vertices(pts: np.ndarray) -> np.ndarray:
        start_idx = len(all_vertices)
        all_vertices.extend(pts)
        return np.arange(start_idx, start_idx + len(pts))

    # 2. Traverse segments in BFS parent-to-child order
    for cyl in cylinders:
        u = cyl["parent_node"]
        v = cyl["child_node"]
        p0 = node_positions[u]
        p1 = node_positions[v]

        seg_vec = p1 - p0
        length = np.linalg.norm(seg_vec)
        if length < 1e-6:
            continue
        t_curr = seg_vec / length

        r_base = cyl["r_base"]
        r_top = cyl["r_top"]

        if u not in node_state:
            # Root trunk segment: initialize an arbitrary clean orthonormal frame
            ref = np.array([1.0, 0.0, 0.0]) if abs(t_curr[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u_curr = ref - np.dot(ref, t_curr) * t_curr
            u_curr /= np.linalg.norm(u_curr)
            v_curr = np.cross(t_curr, u_curr)

            bot_pts = ring_from_frame(p0, u_curr, v_curr, r_base, resolution)
            bot_indices = add_vertices(bot_pts)

            # Cap trunk base
            base_center_idx = len(all_vertices)
            all_vertices.append(p0)
            for i in range(resolution):
                nxt = (i + 1) % resolution
                all_triangles.append([base_center_idx, bot_indices[nxt], bot_indices[i]])
        else:
            parent_top_indices, u_prev, t_prev, _ = node_state[u]
            # Parallel-transport parent's frame to current segment's tangent
            u_curr, v_curr = transport_frame(u_prev, t_prev, t_curr)

            is_single_continuation = len(children_by_node.get(u, [])) == 1
            if is_single_continuation:
                # Reuse exact vertex indices from parent's top ring (zero-seam joint)
                bot_indices = parent_top_indices
            else:
                # Fork branch: start a new ring with transported frame so orientation matches parent
                bot_pts = ring_from_frame(p0, u_curr, v_curr, r_base, resolution)
                bot_indices = add_vertices(bot_pts)

        # Generate top ring at p1 using the exact same transported frame (u_curr, v_curr)
        top_pts = ring_from_frame(p1, u_curr, v_curr, r_top, resolution)
        top_indices = add_vertices(top_pts)
        node_state[v] = (top_indices, u_curr, t_curr, r_top)

        # Stitch quad strip between bottom and top rings
        for i in range(resolution):
            nxt = (i + 1) % resolution
            b0, b1 = bot_indices[i], bot_indices[nxt]
            t0, t1 = top_indices[i], top_indices[nxt]
            all_triangles.append([b0, b1, t1])
            all_triangles.append([b0, t1, t0])

        # Seal terminal branch tips
        if v not in children_by_node:
            tip_center_idx = len(all_vertices)
            all_vertices.append(p1 + t_curr * (r_top * 0.5))
            for i in range(resolution):
                nxt = (i + 1) % resolution
                all_triangles.append([tip_center_idx, top_indices[i], top_indices[nxt]])

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.array(all_vertices)),
        o3d.utility.Vector3iVector(np.array(all_triangles))
    )

    # 3. Seal branch bifurcations with smooth joint spheres
    for node_id, outgoing in children_by_node.items():
        if len(outgoing) >= 2 and node_id in node_state:
            _, _, _, parent_r = node_state[node_id]
            joint_sphere = o3d.geometry.TriangleMesh.create_sphere(
                radius=parent_r * 1.02, resolution=max(8, resolution // 2)
            )
            joint_sphere.translate(node_positions[node_id])
            mesh += joint_sphere

    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color)
    return mesh
    
###################
def estimate_poisson_depth(
    mesh: o3d.geometry.TriangleMesh,
    min_twig_radius: float = 0.005,
    max_depth: int = 12,
) -> int:
    """Computes the Poisson octree depth needed to resolve twigs of `min_twig_radius`."""
    extent = mesh.get_axis_aligned_bounding_box().get_extent()
    max_dim = float(np.max(extent))
    # Ensure at least ~2 octree cells span the twig diameter (cell_size <= min_twig_radius)
    depth = int(np.ceil(np.log2(max_dim / min_twig_radius)))
    return int(np.clip(depth, 8, max_depth))


def close_planar_holes(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Caps open boundary loops (such as uncapped QSM cylinder ends) using triangle fans."""
    work_mesh = o3d.geometry.TriangleMesh(mesh)
    work_mesh.remove_duplicated_vertices()
    work_mesh.remove_degenerate_triangles()
    work_mesh.remove_duplicated_triangles()

    triangles = np.asarray(work_mesh.triangles)
    if len(triangles) == 0:
        return work_mesh

    # Find directed boundary edges (edges belonging to only 1 triangle)
    all_edges = np.vstack([
        triangles[:, [0, 1]],
        triangles[:, [1, 2]],
        triangles[:, [2, 0]],
    ])
    sorted_edges = np.sort(all_edges, axis=1)
    _, inverse, counts = np.unique(
        sorted_edges, axis=0, return_inverse=True, return_counts=True
    )
    boundary_edges = all_edges[counts[inverse] == 1]

    if len(boundary_edges) == 0:
        return work_mesh

    # Build adjacency map of boundary vertices to trace closed loops
    next_vert = {int(u): int(v) for u, v in boundary_edges}
    visited = set()
    vertices = list(np.asarray(work_mesh.vertices))
    new_triangles = list(triangles)

    for start_v in next_vert:
        if start_v in visited:
            continue
        loop = []
        curr = start_v
        while curr not in visited and curr in next_vert:
            visited.add(curr)
            loop.append(curr)
            curr = next_vert[curr]

        # Cap closed loop with an outward-facing centroid triangle fan
        if len(loop) >= 3 and curr == start_v:
            center_idx = len(vertices)
            center_pt = np.mean([vertices[i] for i in loop], axis=0)
            vertices.append(center_pt)
            for i in range(len(loop)):
                v1 = loop[i]
                v2 = loop[(i + 1) % len(loop)]
                new_triangles.append([center_idx, v2, v1])

    capped_mesh = o3d.geometry.TriangleMesh(
        vertices=o3d.utility.Vector3dVector(np.array(vertices)),
        triangles=o3d.utility.Vector3iVector(np.array(new_triangles)),
    )
    capped_mesh.remove_unreferenced_vertices()
    capped_mesh.compute_vertex_normals()
    return capped_mesh


def smooth_watertight_qsm(
    mesh: o3d.geometry.TriangleMesh,
    sample_points: int = 200000,
    poisson_depth: int = 10,
    taubin_iterations: int = 15,
    target_triangles: int | None = None,
) -> o3d.geometry.TriangleMesh:
    """Converts a QSM mesh into a single smoothed, watertight mesh with closed ends."""
    # 1. Cap any open cylinder ends on the input mesh and orient faces outward
    capped_input = close_planar_holes(mesh)
    capped_input.orient_triangles()
    capped_input.compute_triangle_normals()

    # 2. Sample uniform points across walls AND end caps
    pcd = capped_input.sample_points_uniformly(number_of_points=sample_points)
    pcd.normalize_normals()

    # 3. Reconstruct watertight surface (do NOT trim by density so tips stay closed)
    out_mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth, linear_fit=True
    )

    # 4. Keep only the main connected tree component
    triangle_clusters, cluster_n_triangles, _ = (
        out_mesh.cluster_connected_triangles()
    )
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    out_mesh.remove_triangles_by_mask(
        triangle_clusters != cluster_n_triangles.argmax()
    )
    out_mesh.remove_unreferenced_vertices()

    # 5. Smooth without shrinking branch volume
    if taubin_iterations > 0:
        out_mesh = out_mesh.filter_smooth_taubin(
            number_of_iterations=taubin_iterations
        )

    # 6. Optional decimation
    if target_triangles is not None and len(out_mesh.triangles) > target_triangles:
        out_mesh = out_mesh.simplify_quadric_decimation(
            target_number_of_triangles=target_triangles
        )

    # 7. Clean up without deleting boundary faces, and cap any tiny micro-holes
    out_mesh.remove_degenerate_triangles()
    out_mesh.remove_duplicated_triangles()
    out_mesh.remove_duplicated_vertices()
    out_mesh.remove_unreferenced_vertices()
    out_mesh = close_planar_holes(out_mesh)
    out_mesh.compute_vertex_normals()

    return out_mesh

################################# Add back in smaller branches

import numpy as np
import open3d as o3d
import networkx as nx
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse import csr_matrix

def extract_welded_qsm_anchors(clean_qsm: o3d.geometry.TriangleMesh, num_samples: int = 10000):
    """
    Extract centerline-adjusted anchor points and local radii from a single welded mesh
    using Open3D RaycastingScene for exact thickness estimation.
    """
    mesh = o3d.geometry.TriangleMesh(clean_qsm)
    mesh.compute_vertex_normals()

    # Sample surface points and normals
    sampled_pcd = mesh.sample_points_uniformly(number_of_points=num_samples, use_triangle_normal=True)
    surf_pts = np.asarray(sampled_pcd.points)
    surf_normals = np.asarray(sampled_pcd.normals)

    # Use RaycastingScene to shoot rays inward (-normal) and measure local branch diameter
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)

    # Offset ray origin slightly inward to avoid self-intersection on the surface
    eps = 1e-4
    ray_origins = surf_pts - surf_normals * eps
    ray_dirs = -surf_normals
    rays = o3d.core.Tensor(np.hstack([ray_origins, ray_dirs]), dtype=o3d.core.Dtype.Float32)

    ans = scene.cast_rays(rays)
    hit_dist = ans['t_hit'].numpy()

    # Valid finite hits give local diameter; radius is half the hit distance
    bbox_diag = np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound())
    max_plausible_diam = 0.15 * bbox_diag
    valid_hits = np.isfinite(hit_dist) & (hit_dist > 0) & (hit_dist < max_plausible_diam)

    local_radii = np.full(len(surf_pts), 0.005 * bbox_diag)
    local_radii[valid_hits] = 0.5 * hit_dist[valid_hits]

    # Shift surface points inward along -normal by local_radius to approximate internal centerline
    centerline_anchors = surf_pts - surf_normals * local_radii[:, None]

    # Voxel-downsample centerline anchors so trunk doesn't over-dominate crown anchor density
    anchor_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(centerline_anchors))
    voxel_sz = max(0.005 * bbox_diag, 1e-4)
    anchor_pcd, _, idx_list = anchor_pcd.voxel_down_sample_and_trace(
        voxel_size=voxel_sz,
        min_bound=anchor_pcd.get_min_bound() - voxel_sz,
        max_bound=anchor_pcd.get_max_bound() + voxel_sz
    )
    downsampled_anchors = np.asarray(anchor_pcd.points)
    downsampled_radii = np.array([np.median(local_radii[indices]) for indices in idx_list])

    return downsampled_anchors, downsampled_radii, scene

def rotation_matrix_from_vectors(vec1, vec2):
    a = vec1 / np.linalg.norm(vec1)
    b = vec2 / np.linalg.norm(vec2)
    v = np.cross(a, b)
    c = np.dot(a, b)
    if c < -0.999999:
        perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, perp)
        return o3d.geometry.get_rotation_matrix_from_axis_angle(axis / np.linalg.norm(axis) * np.pi)
    s = np.linalg.norm(v)
    if s < 1e-8:
        return np.eye(3)
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + kmat + kmat @ kmat * ((1 - c) / (s ** 2))

def enrich_welded_qsm_mesh(
    clean_qsm: o3d.geometry.TriangleMesh,
    raw_pcd: o3d.geometry.PointCloud,
    surface_clearance=None,
    search_radius=None,
    min_branch_total_length=None,
    twig_tip_radius=None,
    twig_color=(0.18, 0.65, 0.25)
) -> o3d.geometry.TriangleMesh:
    raw_points = np.asarray(raw_pcd.points)
    if len(raw_points) == 0 or len(clean_qsm.vertices) == 0:
        return o3d.geometry.TriangleMesh(clean_qsm)

    bbox_diag = np.linalg.norm(raw_points.max(axis=0) - raw_points.min(axis=0))
    if surface_clearance is None:
        surface_clearance = 0.002 * bbox_diag
    if search_radius is None:
        search_radius = 0.025 * bbox_diag          # Larger reach to bridge from centerline past bark
    if min_branch_total_length is None:
        min_branch_total_length = 0.005 * bbox_diag # Lowered 3x so shorter twigs survive
    if twig_tip_radius is None:
        twig_tip_radius = 0.0005 * bbox_diag

    # 1. Extract internal centerline anchors & RaycastingScene
    qsm_anchors, anchor_radii, scene = extract_welded_qsm_anchors(clean_qsm)

    # 2. Exact surface distance filtering
    query_tensor = o3d.core.Tensor(raw_points, dtype=o3d.core.Dtype.Float32)
    surf_dists = scene.compute_distance(query_tensor).numpy()
    residual_pts = raw_points[surf_dists > surface_clearance]
    print(f"[Welded QSM] Anchors: {len(qsm_anchors)} | Residuals: {len(residual_pts)}")

    if len(residual_pts) == 0:
        return o3d.geometry.TriangleMesh(clean_qsm)

    res_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(residual_pts))
    res_pcd = res_pcd.voxel_down_sample(voxel_size=max(search_radius * 0.25, 1e-4))
    residual_pts = np.asarray(res_pcd.points)

    # 3. Build Constrained MST with anchor-attachment penalty so twigs stay continuous
    num_qsm = len(qsm_anchors)
    all_nodes = np.vstack([qsm_anchors, residual_pts])
    pairs = cKDTree(all_nodes).query_pairs(r=search_radius, output_type='ndarray')
    valid_pairs = pairs[(pairs[:, 0] >= num_qsm) | (pairs[:, 1] >= num_qsm)]

    if len(valid_pairs) == 0:
        print("[Welded QSM] 0 candidate edges — try increasing search_radius.")
        return o3d.geometry.TriangleMesh(clean_qsm)

    euclidean_dists = np.linalg.norm(all_nodes[valid_pairs[:, 0]] - all_nodes[valid_pairs[:, 1]], axis=1)
    
    # Penalize QSM-to-residual links (2.5x) so twigs chain along residual points and attach only once at base
    is_anchor_link = (valid_pairs[:, 0] < num_qsm) | (valid_pairs[:, 1] < num_qsm)
    weights = np.where(is_anchor_link, euclidean_dists * 2.5, euclidean_dists)

    qsm_root_edges = np.column_stack([np.zeros(num_qsm - 1, dtype=int), np.arange(1, num_qsm)])
    rows = np.concatenate([qsm_root_edges[:, 0], valid_pairs[:, 0]])
    cols = np.concatenate([qsm_root_edges[:, 1], valid_pairs[:, 1]])
    vals = np.concatenate([np.full(num_qsm - 1, 1e-9), weights])

    mst = minimum_spanning_tree(csr_matrix((vals, (rows, cols)), shape=(len(all_nodes), len(all_nodes)))).tocoo()
    G = nx.Graph()
    for u, v, w in zip(mst.row, mst.col, mst.data):
        if w > 1e-8:
            # Store true Euclidean distance for length calculations
            true_len = float(np.linalg.norm(all_nodes[u] - all_nodes[v]))
            G.add_edge(int(u), int(v), weight=true_len)

    qsm_set = set(range(num_qsm))
    for comp in list(nx.connected_components(G)):
        if comp.isdisjoint(qsm_set):
            G.remove_nodes_from(comp)

    # 4. Orient outward from QSM anchors and compute total subtree path lengths
    directed_G = nx.DiGraph()
    for anchor in qsm_set:
        if anchor in G:
            for u, v in nx.bfs_edges(G, source=anchor):
                if v >= num_qsm:
                    directed_G.add_edge(u, v, weight=G[u][v]['weight'])

    dist_to_tip = {n: 0.0 for n in directed_G.nodes()}
    for node in reversed(list(nx.topological_sort(directed_G))):
        for child in directed_G.successors(node):
            dist_to_tip[node] = max(dist_to_tip[node], dist_to_tip[child] + directed_G[node][child]['weight'])

    if dist_to_tip:
        max_found = max(dist_to_tip.values())
        print(f"[Welded QSM] Longest candidate twig found: {max_found:.4f} (cutoff: {min_branch_total_length:.4f})")

    kept_edges = [
        (u, v) for u, v in directed_G.edges()
        if (dist_to_tip[v] + directed_G[u][v]['weight']) >= min_branch_total_length
    ]
    print(f"[Welded QSM] Kept branch segments: {len(kept_edges)}")

    if not kept_edges:
        return o3d.geometry.TriangleMesh(clean_qsm)

    # 5. Build tapered cylinders and merge
    updated_mesh = o3d.geometry.TriangleMesh(clean_qsm)
    if not updated_mesh.has_vertex_colors():
        updated_mesh.paint_uniform_color([0.55, 0.38, 0.24])

    z_axis = np.array([0.0, 0.0, 1.0])
    verts_list, tris_list, cols_list = [], [], []
    v_offset = 0

    for u, v in kept_edges:
        p1, p2 = all_nodes[u], all_nodes[v]
        vec = p2 - p1
        length = np.linalg.norm(vec)
        if length < 1e-7:
            continue

        anchor = min((nx.ancestors(directed_G, u) | {u}) & qsm_set)
        parent_r = anchor_radii[anchor]
        base_r = np.clip(parent_r * 0.6, twig_tip_radius * 1.5, 0.003 * bbox_diag)

        total_len = max(dist_to_tip.get(anchor, min_branch_total_length), 1e-6)
        ratio = np.clip(dist_to_tip[v] / total_len, 0.0, 1.0)
        radius = twig_tip_radius + (base_r - twig_tip_radius) * (ratio ** 0.7)

        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=float(radius), height=float(length), resolution=8)
        cyl.rotate(rotation_matrix_from_vectors(z_axis, vec), center=(0, 0, 0))
        cyl.translate(0.5 * (p1 + p2))

        c_verts = np.asarray(cyl.vertices)
        verts_list.append(c_verts)
        tris_list.append(np.asarray(cyl.triangles) + v_offset)
        cols_list.append(np.tile(twig_color, (len(c_verts), 1)))
        v_offset += len(c_verts)

    twigs_mesh = o3d.geometry.TriangleMesh()
    twigs_mesh.vertices = o3d.utility.Vector3dVector(np.vstack(verts_list))
    twigs_mesh.triangles = o3d.utility.Vector3iVector(np.vstack(tris_list))
    twigs_mesh.vertex_colors = o3d.utility.Vector3dVector(np.vstack(cols_list))
    updated_mesh += twigs_mesh
    updated_mesh.compute_vertex_normals()

    return updated_mesh
