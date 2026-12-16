import os
import numpy as np
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from matplotlib import cm
import logging
from pathlib import Path

from monomer_linear_rotor.thermo import (
	read_all_quantum_data_files_with_thermo,
	get_ground_state_dipole_orientation,
	plot_cv_comparison,
	plot_dipole_panel,
	plot_dipole_orientation_comparison,
	compute_angular_probability_density,
	#plot_dipole_orientation_3d,
	#plot_all_molecules_3d,
	compute_angular_distribution_from_eigensystem,
	plot_angular_probability_density_comparison,
	plot_angular_probability_density_temperature_comparison,
)

from pkg_utils.utils import whoami
from pkg_utils.env_report import whom

def get_temperature_list(grid="default"):
	"""
	Return a predefined temperature grid.

	Parameters
	----------
	grid : {"default", "ground_state_dipole_orientation",
			"dipole_orientation", "angular_distribution",
			"heat_capacity"}
		Name of the temperature grid to return.

	Returns
	-------
	numpy.ndarray
		Temperature values in K.

	Raises
	------
	ValueError
		If an unsupported grid name is provided.
	"""

	base_grid = np.arange(0.1, 100.1, 0.1)

	if grid == "ground_state_dipole_orientation":
		return np.array([0.1])

	elif grid == "dipole_orientation":
		return np.concatenate([
			[0.01],
			np.arange(2.0, 101.0, 1.0),
			[200.0],
		])

	elif grid == "angular_distribution":
		return np.array([1.0, 50.0, 100.0])

	elif grid in {"default", "heat_capacity"}:
		return base_grid

	else:
		raise ValueError(
			f"Unknown grid '{grid}'. "
			"Choose from 'default', "
			"'ground_state_dipole_orientation', "
			"'dipole_orientation', "
			"'angular_distribution', or 'heat_capacity'."
		)


analysis_options = {

	# ========================================================
	# Ground-state dipole orientation
	# ========================================================

	"ground_state_dipole_orientation": {
		"temperature_list": get_temperature_list(
			"ground_state_dipole_orientation"
		),
		"calculate_ground_state_dipole_orientation": False,
	},

	# ========================================================
	# Angular probability density
	# ========================================================

	"angular_distribution": {
		"temperature_list": get_temperature_list("angular_distribution"),
		"angular_probability_density": False,
	},

	# ========================================================
	# Dipole orientation comparison
	# ========================================================

	"dipole_orientation": {
		"temperature_list": get_temperature_list("dipole_orientation"),
		"comparison_dipole_orientation": True,
	},

	# ========================================================
	# Rotational heat capacity
	# ========================================================

	"heat_capacity": {
		"temperature_list": get_temperature_list("heat_capacity"),
		"calculate_heat_capacity": False,
	},

}

# Ground-state dipole orientation
if analysis_options["ground_state_dipole_orientation"]["calculate_ground_state_dipole_orientation"]:
	temperature_list = analysis_options["ground_state_dipole_orientation"]["temperature_list"]

# Angular probability density
if analysis_options["angular_distribution"]["angular_probability_density"]:
	temperature_list = analysis_options["angular_distribution"]["temperature_list"]


# Dipole orientation comparison
if analysis_options["dipole_orientation"]["comparison_dipole_orientation"]:
	temperature_list = analysis_options["dipole_orientation"]["temperature_list"]

# Heat capacity
if analysis_options["heat_capacity"]["calculate_heat_capacity"]:
	temperature_list = analysis_options["heat_capacity"]["temperature_list"]

debug = True #True  # Set to True for debugging

if debug:
	print("\nTemperature list:")
	print("-" * 30)

	for i, T in enumerate(temperature_list, start=1):
		print(f"{i:3d}.  {T:8.1f} K")

	print("-" * 30)


output_dir = Path("/Users/tapas/academic-project/results")
output_dir.mkdir(parents=True, exist_ok=True)

quantum_data_root_dir="/Volumes/Schrodinger/pcsa-backup/outputs-of-exeact-diagonalization/"
#jmax_list=list(range(20, 41, 5))
jmax_list=[60]
electric_field_list=[100, 200, 300, 400]
#electric_field_list=[400]
unit_want="wavenumber"
#unit_want="SI",

all_results = {}

for mol in ["HF", "HCl", "HBr", "HI"]:
	thermo_dict = read_all_quantum_data_files_with_thermo(
		quantum_data_root_dir=quantum_data_root_dir,
		molecule=mol,
		electric_field_list=electric_field_list,
		jmax_list=jmax_list,
		#temperature_list=get_temperature_list("heat_capacity"),
		temperature_list=temperature_list,
		spin_type="spinless",
		unit_want=unit_want,
		export_csv=False,
		export_plot=False,
		output_summary_dir=output_dir
	)
	all_results[mol] = thermo_dict

if analysis_options["ground_state_dipole_orientation"]["calculate_ground_state_dipole_orientation"]:
	"""
	Calculate dipole orientation at 1.0 K and compare numerical
	results with the analytical weak-field approximation.
	"""
	get_ground_state_dipole_orientation(all_results, temperature_list)


if analysis_options["angular_distribution"]["angular_probability_density"]:

	filename = (
		f"angular_probability_density_T1K_and_T100K_"
		f"E{electric_field_list[0]}kVcm.png"
	)

	plot_angular_probability_density_temperature_comparison(
		thermo_dict_by_molecule=all_results,
		electric_field=electric_field_list[0],
		temperature_list=temperature_list,
		out_path=output_dir / filename,
	)

	"""
	filename = (
		"angular_probability_density_"
		"temperature_field_comparison.png"
	)

	plot_angular_probability_density_comparison(
		thermo_dict_by_molecule=all_results,
		electric_field_list=electric_field_list,
		temperature_grid=temperature_grid,
		out_path=output_dir / filename,
	)
	"""

if False:
	plot_dipole_orientation_3d(
		thermo_dict_by_molecule=all_results,
		get_temperature_list=get_temperature_list,
		out_dir="/Users/tapas/academic-project/results/dipole_orientation_3D"
	)

	plot_all_molecules_3d(
		thermo_dict_by_molecule=all_results,
		get_temperature_list=get_temperature_list,
		out_path="/Users/tapas/academic-project/results/dipole_orientation/all_molecules_3D.png",
	)

	plot_dipole_orientation_comparison(
		thermo_dict_by_molecule=all_results,
		get_temperature_list=get_temperature_list,
		unit_want=unit_want,
		out_dir = f"/Users/tapas/academic-project/results/"
	)

out_dir = Path("/Users/tapas/academic-project/results/")
out_dir.mkdir(parents=True, exist_ok=True)

save_path = out_dir / "dipole_orientation_comparison.png"

plot_dipole_orientation_comparison(
	thermo_dict_by_molecule=all_results,
	electric_field_list=electric_field_list,
	get_temperature_list=temperature_list,
	save_path=save_path,
)

plt.show()

whoami()

if False:
	filename = f"Cv_rot_{mol}_E{electric_field_list[0]}kVcm_upto_100K.png"
	#filename = f"Cv_rot_E{electric_field_list[0]}kVcm_upto_100K.png"
	plot_cv_comparison(
		thermo_dict_by_molecule=all_results,
		get_temperature_list=get_temperature_list,
		unit_want=unit_want,
		out_path = f"/Users/tapas/academic-project/results/{filename}"
	)
