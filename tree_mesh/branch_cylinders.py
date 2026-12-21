import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from collections import deque


def build_directed_tree(lineset: o3d.geometry.LineSet, root_idx: int = None):
	"""
	Orients an undirected MST LineSet into a directed parent-to-child tree
	starting from the lowest Z-coordinate node (root) unless specified.
	"""
	nodes = np.asarray(lineset.points)
	edges = np.asarray(lineset.lines)

	if root_idx is None:
		root_idx = int(np.argmin(nodes[:, 2]))

	adj = {i: [] for i in range(len(nodes))}
	for u, v in edges:
		adj[u].append(v)
		adj[v].append(u)

	parent_map = {root_idx: None}
	children_map = {i: [] for i in range(len(nodes))}
	bfs_order = []

	queue = deque([root_idx])
	visited = {root_idx}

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


def extract_segment_points(
	pcd_points: np.ndarray,
	kdtree: cKDTree,
	p_start: np.ndarray,
	p_end: np.ndarray,
	search_radius: float
) -> np.ndarray:
	"""
	Extracts points within a cylindrical bounding volume around an MST edge.
	"""
	seg_vec = p_end - p_start
	seg_len = np.linalg.norm(seg_vec)
	if seg_len < 1e-6:
		return np.empty((0, 3))

	axis = seg_vec / seg_len
	midpoint = 0.5 * (p_start + p_end)

	# Spherical broad-phase query
	sphere_rad = 0.5 * seg_len + search_radius
	candidate_idx = kdtree.query_ball_point(midpoint, sphere_rad)
	if not candidate_idx:
		return np.empty((0, 3))

	candidates = pcd_points[candidate_idx]
	rel = candidates - p_start

	# Project onto edge axis to filter longitudinal bounds
	t = rel @ axis
	in_length = (t >= 0.0) & (t <= seg_len)

	# Filter radial distance
	perp = rel[in_length] - np.outer(t[in_length], axis)
	radial_dist = np.linalg.norm(perp, axis=1)

	return candidates[in_length][radial_dist <= search_radius]


def fit_generalized_cylinder(
	points: np.ndarray,
	p_start: np.ndarray,
	p_end: np.ndarray,
	expected_r_base: float = None,
	allometric_weight: float = 0.6,
	taper_prior: float = 0.96
):
	"""
	Fits a tapered generalized cylinder (frustum) along an MST segment using
	distance-weighted non-linear least squares with allometric constraints.
	"""
	seg_vec = p_end - p_start
	length = np.linalg.norm(seg_vec)
	axis_init = seg_vec / max(length, 1e-8)

	# Fallback if point cloud is too sparse/occluded around this twig
	if len(points) < 8:
		r_b = expected_r_base if expected_r_base is not None else 0.005
		r_t = r_b * taper_prior
		return p_start, p_end, r_b, r_t

	# Initial radial distance from MST edge
	rel = points - p_start
	t_proj = np.clip((rel @ axis_init) / length, 0.0, 1.0)
	perp_dists = np.linalg.norm(rel - np.outer(rel @ axis_init, axis_init), axis=1)

	r_init = np.median(perp_dists)
	if expected_r_base is not None:
		r_init = np.clip(r_init, expected_r_base * 0.4, expected_r_base * 1.15)

	# Distance weights (down-weight bark outliers & neighboring foliage)
	residuals_init = np.abs(perp_dists - r_init)
	sigma = max(np.median(residuals_init) * 1.4826, 0.003)
	weights = np.exp(-0.5 * (residuals_init / sigma) ** 2)

	# Optimize [offset_x, offset_y, offset_z, r_base, r_top]
	# Keeps endpoints anchored to MST topology while allowing small radial shifts
	x0 = np.array([0.0, 0.0, 0.0, r_init, r_init * taper_prior])

	def residuals(params):
		offset = params[:3]
		r_base, r_top = params[3], params[4]

		shifted_rel = rel - offset
		along = shifted_rel @ axis_init
		u = np.clip(along / length, 0.0, 1.0)

		radial_dist = np.linalg.norm(shifted_rel - np.outer(along, axis_init), axis=1)
		r_interp = (1.0 - u) * r_base + u * r_top

		geom_res = np.sqrt(weights) * (radial_dist - r_interp)

		# Regularizers: anchor to MST skeleton, enforce taper, apply allometric prior
		anchor_res = 2.0 * offset
		taper_res = np.array([1.5 * (r_top - taper_prior * r_base)])

		if expected_r_base is not None:
			allo_res = np.array([
				allometric_weight * np.sqrt(len(points)) * (r_base - expected_r_base)
			])
			return np.concatenate([geom_res, anchor_res, taper_res, allo_res])

		return np.concatenate([geom_res, anchor_res, taper_res])

	max_r = expected_r_base * 1.2 if expected_r_base is not None else np.max(perp_dists) * 1.2
	lower = [-0.05, -0.05, -0.05, 0.0015, 0.0015]
	upper = [0.05, 0.05, 0.05, max(max_r, 0.005), max(max_r, 0.005)]

	res = least_squares(residuals, x0, bounds=(lower, upper), loss="soft_l1", f_scale=0.01)

	offset_opt = res.x[:3]
	r_base_opt = float(res.x[3])
	r_top_opt = float(res.x[4])

	return p_start + offset_opt, p_end + offset_opt, r_base_opt, r_top_opt


def create_frustum_mesh(
	p_start: np.ndarray,
	p_end: np.ndarray,
	r_base: float,
	r_top: float,
	resolution: int = 16,
	color=(0.45, 0.28, 0.15)
) -> o3d.geometry.TriangleMesh:
	"""
	Constructs a watertight tapered cylinder (frustum) mesh between p_start and p_end.
	"""
	vec = p_end - p_start
	length = np.linalg.norm(vec)
	if length < 1e-6:
		return o3d.geometry.TriangleMesh()

	# Build frustum along +Z from z=0 to z=length
	angles = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
	cos_a, sin_a = np.cos(angles), np.sin(angles)

	bottom_ring = np.column_stack([r_base * cos_a, r_base * sin_a, np.zeros(resolution)])
	top_ring = np.column_stack([r_top * cos_a, r_top * sin_a, np.full(resolution, length)])
	vertices = np.vstack([bottom_ring, top_ring])

	triangles = []
	for i in range(resolution):
		nxt = (i + 1) % resolution
		b0, b1 = i, nxt
		t0, t1 = i + resolution, nxt + resolution
		triangles.append([b0, b1, t1])
		triangles.append([b0, t1, t0])

	mesh = o3d.geometry.TriangleMesh(
		o3d.utility.Vector3dVector(vertices),
		o3d.utility.Vector3iVector(triangles)
	)

	# Rotate +Z to match segment direction
	z_axis = np.array([0.0, 0.0, 1.0])
	direction = vec / length
	rot_axis = np.cross(z_axis, direction)
	norm_rot = np.linalg.norm(rot_axis)

	if norm_rot > 1e-6:
		rot_axis /= norm_rot
		angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
		R = o3d.geometry.get_rotation_matrix_from_axis_angle(rot_axis * angle)
		mesh.rotate(R, center=(0, 0, 0))
	elif np.dot(z_axis, direction) < 0:
		R = o3d.geometry.get_rotation_matrix_from_axis_angle(np.array([1.0, 0.0, 0.0]) * np.pi)
		mesh.rotate(R, center=(0, 0, 0))

	mesh.translate(p_start)
	mesh.compute_vertex_normals()
	mesh.paint_uniform_color(color)
	return mesh


def reconstruct_qsm_from_mst(
	pcd: o3d.geometry.PointCloud,
	mst_lineset: o3d.geometry.LineSet,
	max_trunk_radius: float = 0.5,
	da_vinci_exponent: float = 2.2,
	allometric_weight: float = 0.6
):
	"""
	Reconstructs a complete Quantitative Structure Model (QSM) from an Open3D
	PointCloud and an MST LineSet.

	Returns:
	- cylinders: List of dicts with geometry & volume per segment.
	- combined_mesh: Merged Open3D TriangleMesh of the reconstructed tree.
	"""
	pcd_points = np.asarray(pcd.points)
	kdtree = cKDTree(pcd_points)

	nodes, bfs_order, parent_map, children_map = build_directed_tree(mst_lineset)

	# Precompute subtree path lengths for proportional Da Vinci splitting at forks
	subtree_len = {i: 0.0 for i in range(len(nodes))}
	for u in reversed(bfs_order):
		for v in children_map[u]:
			edge_l = np.linalg.norm(nodes[v] - nodes[u])
			subtree_len[u] += edge_l + subtree_len[v]

	node_top_radius = {}
	cylinders = []
	combined_mesh = o3d.geometry.TriangleMesh()

	for u in bfs_order:
		children = children_map[u]
		if not children:
			continue

		# Determine expected radii for outgoing child edges using Da Vinci's Rule:
		# r_parent^k = sum(r_child_i^k), weighted by child subtree length
		if u in node_top_radius:
			r_parent = node_top_radius[u]
			child_weights = []
			for v in children:
				w = np.linalg.norm(nodes[v] - nodes[u]) + subtree_len[v]
				child_weights.append(max(w, 1e-4))
			total_w = sum(child_weights)
			expected_radii = [
				r_parent * ((w / total_w) ** (1.0 / da_vinci_exponent))
				for w in child_weights
			]
		else:
			# Root node: unconstrained initial trunk fit bounded by max_trunk_radius
			expected_radii = [None] * len(children)

		for v, exp_r in zip(children, expected_radii):
			p_start = nodes[u]
			p_end = nodes[v]
			search_rad = (exp_r * 1.8) if exp_r is not None else max_trunk_radius

			seg_pts = extract_segment_points(pcd_points, kdtree, p_start, p_end, search_rad)
			p0_fit, p1_fit, r_base, r_top = fit_generalized_cylinder(
				seg_pts,
				p_start,
				p_end,
				expected_r_base=exp_r,
				allometric_weight=allometric_weight
			)

			node_top_radius[v] = r_top

			length = np.linalg.norm(p1_fit - p0_fit)
			volume = (np.pi * length / 3.0) * (r_base**2 + r_base * r_top + r_top**2)

			cylinders.append({
				"parent_node": u,
				"child_node": v,
				"p_start": p0_fit,
				"p_end": p1_fit,
				"r_base": r_base,
				"r_top": r_top,
				"length": length,
				"volume": volume
				})
		combined_mesh += create_frustum_mesh(p0_fit, p1_fit, r_base, r_top)
	return cylinders, combined_mesh

import numpy as np
import open3d as o3d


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

####
