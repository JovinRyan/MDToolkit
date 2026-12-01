import os 
from MDToolkit.data.objects import Topology, Simulation, LAMMPS_CustomDump_Reader, InMemorySimulation
from MDToolkit.analysis.current import qv_current
from MDToolkit.utils.structure_file_utils import create_elements_dictionary
from MDToolkit.IO.write_file import export_numeric_data

frequency = 25
ensembles = [1, 2, 3, 4, 5]
ion_spcs = ["Cs", "Cl"]

for ensemble in ensembles:
    file_dir = f"/media/jrjoseph/Elements1/projects/fem_memristor/md_simulations/cscl_graphene_midswitch_ls6/v{ensemble}"
    file_name = f"cscl_velocities_prod_ss_run{ensemble}.out"

    file_path = os.path.join(file_dir, file_name)

    type_mapping = {2 : "Cl", 3 : "Cs"}
    charges_dict = {2 : -1, 3 : 1}

    topol = Topology(type_mapping, create_elements_dictionary(), charges_dict=charges_dict)

    simulation = InMemorySimulation(file_path, topol, LAMMPS_CustomDump_Reader, cpp_init = False)

    current_data = qv_current(simulation, ion_spcs=ion_spcs)

    export_numeric_data(current_data, f"CsCl_ss_run{ensemble}_qv_current.csv", file_path=f"{file_dir}/../")
