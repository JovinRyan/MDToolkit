import os 
from MDToolkit.data.objects import Topology, Frame, Simulation, LAMMPS_CustomDump_Reader, MultiSimulation
from MDToolkit.utils.structure_file_utils import create_elements_dictionary
from MDToolkit.analysis.current import ion_translocation
from MDToolkit.data.misc_objects import  BoxVolume, CylinderVolume
from MDToolkit.IO.read_file import read_lammps_log_file
import pandas as pd
from MDToolkit.IO.write_file import export_numeric_data

runs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

frequency = 50 # MHz

for run in runs:
    if frequency == 200:
        times = [20, 40, 60, 80]
    elif frequency == 25:
        times = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
    else:
        times = [20, 40, 60, 80, 100, 120, 140, 160, 180]

    if frequency == 25:
        filedir = f"/media/jrjoseph/Elements1/projects/fem_memristor/md_simulations/cscl_graphene_{frequency}MHz_ls6/v{run}"
    else:
        filedir = f"/media/jrjoseph/Elements/projects/fem_memristor/md_simulations/cscl_graphene_{frequency}MHz_ls6/v{run}"
    filenames = [f"cscl_graphene_prod_{time}ns_run{run}.out" for time in times]

    filepaths = [os.path.join(filedir, filename) for filename in filenames]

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

    simulation = MultiSimulation(filepaths, topol, LAMMPS_CustomDump_Reader, cpp_init = False)
    translocations = ion_translocation(simulation, ion_spcs)

    flat = pd.json_normalize(translocations, sep="_").to_dict(orient="records")[0]

    export_numeric_data(flat, f"CsCl_{frequency}MHz_run{run}_{max(times)}ns_translocations.csv", file_path=f"{filedir}/../")

#frequency = 25
#ensembles = [1, 2, 3, 4, 5]
#ion_spcs = ["Cs", "Cl"]

#for ensemble in ensembles:
#    file_dir = f"/media/jrjoseph/Elements1/projects/fem_memristor/md_simulations/cscl_graphene_midswitch_ls6/v{ensemble}"
#    file_name = f"cscl_velocities_prod_ss_run{ensemble}.out"
#
#    file_path = os.path.join(file_dir, file_name)

#    type_mapping = {2 : "Cl", 3 : "Cs"}
#    charges_dict = {2 : -1, 3 : 1}
#
#    topol = Topology(type_mapping, create_elements_dictionary(), charges_dict=charges_dict)
#
#    simulation = Simulation(file_path, topol, LAMMPS_CustomDump_Reader, cpp_init = False)
#
#    current_data = ion_translocation(simulation, ion_spcs=ion_spcs)
#
#    flat = pd.json_normalize(current_data, sep="_").to_dict(orient="records")[0]
#
#    export_numeric_data(flat, f"CsCl_ss_run{ensemble}_translocation_current.csv", file_path=f"{file_dir}/../")
