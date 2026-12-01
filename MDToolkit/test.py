import os 
from MDToolkit.data.objects import Topology, Frame, Simulation, LAMMPS_CustomDump_Reader, MultiSimulation
from MDToolkit.utils.structure_file_utils import create_elements_dictionary
from MDToolkit.analysis.current import ion_translocation, frame_ion_axial_pos
from MDToolkit.data.misc_objects import  BoxVolume, CylinderVolume
from MDToolkit.IO.read_file import read_lammps_log_file
import pandas as pd
from MDToolkit.IO.write_file import export_numeric_data

time = 20 # ns
frequency = 200 # MHz
run = 1

filedir = f"/media/jrjoseph/Elements/projects/fem_memristor/md_simulations/cscl_graphene_{frequency}MHz_ls6/v{run}"
filename = f"cscl_graphene_prod_{time}ns_run{run}.out"
filepath = os.path.join(filedir, filename)

type_mapping = {
    1 : "C",
    2 : "Cl",
    3 : "Cs",
    4 : "H",
    5 : "O",
}

charges_dict = {
    1 : 0.0,
    2 : -1.0,
    3 : 1.0,
    4 : 0.4238,
    5 : -0.8476
}

ion_spcs = ["Cs", "Cl"]

topol = Topology(type_mapping, elements_dict = create_elements_dictionary(), charges_dict = charges_dict)

simulation = Simulation(filepath, topol, LAMMPS_CustomDump_Reader, cpp_init = False)

v1 = BoxVolume([-50, -25, -25], [-3, 25, 25])
vtrans = CylinderVolume([-3, 0, 0], [3, 0, 0], 5.0)
v2 = BoxVolume([3, -25, -25], [50, 25, 25])

translocations = ion_translocation(simulation, ion_spcs)

flat = pd.json_normalize(translocations, sep="_").to_dict(orient="records")[0]

export_numeric_data(flat, f"TESTCsCl_{frequency}MHz_run{run}_{20}ns_translocations.csv", file_path=f"{filedir}/../")


import matplotlib.pyplot as plt

plt.scatter(flat["timesteps"], flat["cumulative_charge_translocation"])
plt.show()