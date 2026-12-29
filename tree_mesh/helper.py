import laspy
import numpy as np
import open3d as o3d

def load_data(pc_data_file=None):
	# Read the .laz file
	las = laspy.read(pc_data_file)

	# Extract and stack xyz coordinates
	points = np.vstack((las.x, las.y, las.z)).T
	points -= points.mean(axis=0) # center at origin
	
	# compute the mean/centroid
	points -= np.mean(points, axis = 0) # points - centroid

	# Open3D PointCloud
	pcd = o3d.geometry.PointCloud()
	pcd.points = o3d.utility.Vector3dVector(points)
	
	# plot with color: native RGB if present or with green/brown elevation gradient
	#if {"red", "green", "blue"}.issubset(las.point_format.dimension_names):
	#	colors = np.vstack((las.red, las.green, las.blue)).T / 65535.0
	#else:
	#	colors = elevation_to_rgb(points[:, 2])
	#pcd.colors = o3d.utility.Vector3dVector(colors)

	print(f"[Load Data] Input data points = {len(np.asarray(pcd.points))}")
	
	return pcd
	

def compare_graphs(pcd_original, pcd_new,
					show_wireframe=False, show_back_face=False,
					window_name="",
					canopy_zoom=False,
					save_png=False):

	pcd_new.paint_uniform_color([1.0, 0.0, 0.0])  # Color new axis red

	# Color original points grey for contrast
	pcd_original.paint_uniform_color([0.7, 0.7, 0.7])
	
	vis = o3d.visualization.VisualizerWithKeyCallback()
	vis.create_window(window_name=f"Toggle (T): {window_name}", width=1000, height=820)
	vis.add_geometry(pcd_original)
	
	# toggle between graphs
	state = {"visible": True}
	def toggle_geometry(vis):
		if state["visible"]:
			vis.remove_geometry(pcd_original, reset_bounding_box=False)
			vis.add_geometry(pcd_new, reset_bounding_box=False)
		else:
			vis.remove_geometry(pcd_new, reset_bounding_box=False)
			vis.add_geometry(pcd_original, reset_bounding_box=False)
		state["visible"] = not state["visible"]
		return False
	
	vis.register_key_callback(ord("T"), toggle_geometry)

	render_opt = vis.get_render_option()

	# set background color
	render_opt.background_color = np.asarray([0.05, 0.05, 0.05])  # Dark, but not black
	# set point size
	render_opt.point_size = 2.0

	# show wireframes and faces
	render_opt.mesh_show_wireframe = show_wireframe
	render_opt.mesh_show_back_face = show_back_face

	if canopy_zoom:
		# center for canopy screenshots:
		# Set Camera to Right-Side-Up Isometric ALS View (+Z Up)
		view_ctl = vis.get_view_control()
		view_ctl.set_lookat([0.0, 0.0, 0.0])         # Look at the centered cloud origin (X, Y, Z)
		view_ctl.set_up([0.0, 0.0, 1.0])             # Force +Z (elevation) to point straight UP, [ux, uy, uz] representing the camera's upward orientation
		view_ctl.set_front([0.0, -1.0, 0.0])         # View from the South looking North, [fx, fy, fz] indicating the position of the camera relative to the lookat point
		view_ctl.set_zoom(0.25)                       # Frame the full tile (1 fully out)
	else:
		# center for full tree  screenshots:
		# Set Camera to Right-Side-Up Isometric ALS View (+Z Up)
		view_ctl = vis.get_view_control()
		view_ctl.set_lookat([0.0, 0.0, -9.0])         # Look at the centered cloud origin (X, Y, Z)
		view_ctl.set_up([0.0, 0.0, 1.0])             # Force +Z (elevation) to point straight UP, [ux, uy, uz] representing the camera's upward orientation
		view_ctl.set_front([0.0, -1.0, 0.0])         # View from the South looking North, [fx, fy, fz] indicating the position of the camera relative to the lookat point
		view_ctl.set_zoom(0.55)                       # Frame the full tile (1 fully out)

	'''
	# Set Camera to Right-Side-Up Isometric ALS View (+Z Up)
	view_ctl = vis.get_view_control()
	view_ctl.set_lookat([0.0, 0.0, 0.0])         # Look at the centered cloud origin (X, Y, Z)
	view_ctl.set_up([0.0, 0.0, 1.0])             # Force +Z (elevation) to point straight UP, [ux, uy, uz] representing the camera's upward orientation
	view_ctl.set_front([0.0, -1.0, 0.0])         # View from the South looking North, [fx, fy, fz] indicating the position of the camera relative to the lookat point
	view_ctl.set_zoom(1.0)                       # Frame the full tile (1 fully out)
	'''

	vis.run()
	
	if save_png:
		vis.capture_screen_image(f"{window_name}.png", do_render=True)
	vis.destroy_window()
