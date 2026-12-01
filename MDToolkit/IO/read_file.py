from pathlib import Path
import numpy as np
from io import StringIO
import pandas as pd
from MDToolkit.data.objects import Frame, Topology
from MDToolkit.data.misc_objects import BoxVolume, TriclinicBoxVolume
from MDToolkit.utils.structure_file_utils import create_elements_dictionary

def lammps_data_file_to_topology(filepath, elements_dict : dict = None):
    '''
    '''
    if elements_dict is None:
        elements_dict = create_elements_dictionary()
    
    mass_lines = []
    with open(filepath, "r", encoding = "ascii") as f:
        in_masses = False
        for line in f:
            if line.strip() == "Masses":
                in_masses = True
                next(f) 
                continue
            if in_masses:
                if not line.strip():
                    break

                mass_lines.append(line.rstrip("\n"))

    mass_mapping = {int(line.split(" ")[0]) : float(line.split(" ")[1]) for line in mass_lines}

    type_mapping = {
        i : min(
            elements_dict.keys(),
            key = lambda element: abs(
                elements_dict[element]["AtomicMass"] - mass_mapping[i]
            )
        )
        for i in mass_mapping.keys()
    }

    return Topology(type_mapping, elements_dict)

def lammps_data_file_to_frame(filepath : Path, topology : Topology = None, elements_dict = create_elements_dictionary()):
    '''
    '''

    atom_styles = {
        "atomic" : ["id", "type", "x", "y", "z"],
        "charge" : ["id", "type", "q", "x", "y", "z"],
        "full" : ["id", "mol", "type", "q", "x", "y", "z"]
    }

    if topology is None:
        topology = lammps_data_file_to_topology(filepath, elements_dict)

    frame = Frame(topology)

    type_to_charge = {}

    with open(filepath, "r") as f:

        in_atoms = False
        in_bonds = False
        in_angles = False

        atom_idx = 0
        bond_idx = 0
        angle_idx = 0

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.endswith(" atoms"):

                frame.num_atoms = int(line.split()[0])

                frame.ids = np.empty(frame.num_atoms, dtype = np.int32)
                frame.types = np.empty(frame.num_atoms, dtype = np.int32)
                frame.positions = np.empty((frame.num_atoms, 3), dtype = np.float64)

            elif line.endswith(" bonds"):

                num_bonds = int(line.split()[0])

                frame.topology.bonds = np.empty(
                    (num_bonds, 4),
                    dtype = np.int32
                )

            elif line.endswith(" angles"):

                num_angles = int(line.split()[0])

                frame.topology.angles = np.empty(
                    (num_angles, 5),
                    dtype = np.int32
                )

            elif line.endswith(" xlo xhi"):

                xlo, xhi = map(float, line.split()[:2])

            elif line.endswith(" ylo yhi"):

                ylo, yhi = map(float, line.split()[:2])

            elif line.endswith(" zlo zhi"):

                zlo, zhi = map(float, line.split()[:2])

                frame.box = BoxVolume(
                    [xlo, ylo, zlo],
                    [xhi, yhi, zhi]
                )

            elif line.startswith("Atoms"):

                atom_style = line.split("#", maxsplit = 1)[-1].strip()

                if atom_style not in atom_styles:
                    raise ValueError(f"Unsupported atom style '{atom_style}'")

                column_map = {
                    name : i
                    for i, name in enumerate(atom_styles[atom_style])
                }

                if "mol" in column_map:
                    frame.mol_ids = np.empty(frame.num_atoms, dtype = np.int32)

                in_atoms = True
                in_bonds = False
                in_angles = False

                next(f)

            elif line.startswith("Bonds"):

                in_atoms = False
                in_bonds = True
                in_angles = False

                next(f)

            elif line.startswith("Angles"):

                in_atoms = False
                in_bonds = False
                in_angles = True

                next(f)

            elif line.startswith("Velocities"):
                in_atoms = False
                in_bonds = False
                in_angles = False

            elif in_atoms:

                fields = line.split()

                atom_type = int(fields[column_map["type"]])

                frame.ids[atom_idx] = int(fields[column_map["id"]])
                frame.types[atom_idx] = atom_type

                if frame.mol_ids is not None:
                    frame.mol_ids[atom_idx] = int(fields[column_map["mol"]])

                frame.positions[atom_idx, 0] = float(fields[column_map["x"]])
                frame.positions[atom_idx, 1] = float(fields[column_map["y"]])
                frame.positions[atom_idx, 2] = float(fields[column_map["z"]])

                if "q" in column_map and atom_type not in type_to_charge:
                    type_to_charge[atom_type] = float(fields[column_map["q"]])

                atom_idx += 1

            elif in_bonds:

                fields = line.split()
                
                frame.topology.bonds[bond_idx, 0] = int(fields[0])
                frame.topology.bonds[bond_idx, 1] = int(fields[1])
                frame.topology.bonds[bond_idx, 2] = int(fields[2])
                frame.topology.bonds[bond_idx, 3] = int(fields[3])

                bond_idx += 1

            elif in_angles:

                fields = line.split()

                frame.topology.angles[angle_idx, 0] = int(fields[0])
                frame.topology.angles[angle_idx, 1] = int(fields[1])
                frame.topology.angles[angle_idx, 2] = int(fields[2])
                frame.topology.angles[angle_idx, 3] = int(fields[3])
                frame.topology.angles[angle_idx, 4] = int(fields[4])

                angle_idx += 1

    order = np.argsort(frame.ids)

    frame.ids = frame.ids[order]
    frame.types = frame.types[order]
    frame.positions = frame.positions[order]

    if frame.mol_ids is not None:
        frame.mol_ids = frame.mol_ids[order]
    
    frame.topology.rewrite_charges(type_to_charge)

    return frame

def packmol_pdb_file_to_frame(filepath: Path, topology: Topology = None, elements_dict=create_elements_dictionary()):
    '''
    '''

    atom_data = []

    with open(filepath, "r") as f:
        for line in f:

            if not line.startswith(("ATOM", "HETATM")):
                continue

            atom_data.append({
                "id": int(line[6:11]),
                "mol": int(line[22:26]),
                "element": line[76:78].strip(),
                "x": float(line[30:38]),
                "y": float(line[38:46]),
                "z": float(line[46:54]),
            })

    if topology is None:

        unique_elements = sorted({
            atom["element"]
            for atom in atom_data
        })

        type_mapping = {
            i + 1: element
            for i, element in enumerate(unique_elements)
        }

        topology = Topology(type_mapping, elements_dict)

    element_to_type = {
        element: atom_type
        for atom_type, element in topology.type_mapping.items()
    }

    frame = Frame(topology)

    frame.num_atoms = len(atom_data)

    frame.ids = np.empty(frame.num_atoms, dtype=np.int32)
    frame.types = np.empty(frame.num_atoms, dtype=np.int32)
    frame.mol_ids = np.empty(frame.num_atoms, dtype=np.int32)
    frame.positions = np.empty((frame.num_atoms, 3), dtype=np.float64)

    for i, atom in enumerate(atom_data):

        frame.ids[i] = atom["id"]
        frame.types[i] = element_to_type[atom["element"]]
        frame.mol_ids[i] = atom["mol"]

        frame.positions[i, 0] = atom["x"]
        frame.positions[i, 1] = atom["y"]
        frame.positions[i, 2] = atom["z"]

    order = np.argsort(frame.ids)

    frame.ids = frame.ids[order]
    frame.types = frame.types[order]
    frame.mol_ids = frame.mol_ids[order]
    frame.positions = frame.positions[order]

    return frame

def cif_file_to_frame(file_path : Path, topology : Topology = None, elements_dict = create_elements_dictionary()):
    '''
    '''

    a = b = c = None
    alpha = beta = gamma = None

    atom_data = []

    in_atom_loop = False

    with open(file_path, "r", encoding="ascii") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            if line.startswith("_cell_length_a"):
                a = float(line.split()[-1])

            elif line.startswith("_cell_length_b"):
                b = float(line.split()[-1])

            elif line.startswith("_cell_length_c"):
                c = float(line.split()[-1])

            elif line.startswith("_cell_angle_alpha"):
                alpha = float(line.split()[-1])

            elif line.startswith("_cell_angle_beta"):
                beta = float(line.split()[-1])

            elif line.startswith("_cell_angle_gamma"):
                gamma = float(line.split()[-1])

            elif line.startswith("_atom_site_type_symbol"):
                in_atom_loop = True
                continue

            elif in_atom_loop:

                if line.startswith("_"):
                    continue

                if line.startswith("loop_"):
                    break

                fields = line.split()

                atom_data.append({
                    "element" : ''.join(
                        c for c in fields[0]
                        if c.isalpha()
                    ),
                    "fractional_position" : [
                        float(fields[3]),
                        float(fields[4]),
                        float(fields[5])
                    ]
                })

    if topology is None:

        unique_elements = sorted({
            atom["element"]
            for atom in atom_data
        })

        type_mapping = {
            i + 1 : element
            for i, element in enumerate(unique_elements)
        }

        topology = Topology(
            type_mapping,
            elements_dict
        )

    element_to_type = {
        element : atom_type
        for atom_type, element in topology.type_mapping.items()
    }

    frame = Frame(topology)

    tol = 1e-6

    if (
        np.isclose(alpha, 90.0, atol=tol) and
        np.isclose(beta, 90.0, atol=tol) and
        np.isclose(gamma, 90.0, atol=tol)
    ):

        frame.box = BoxVolume(
            [0.0, 0.0, 0.0],
            [a, b, c]
        )

    else:

        frame.box = TriclinicBoxVolume(
            [a, b, c],
            [alpha, beta, gamma]
        )

    frame.num_atoms = len(atom_data)

    frame.ids = np.arange(
        1,
        frame.num_atoms + 1,
        dtype=np.int32
    )

    frame.types = np.empty(
        frame.num_atoms,
        dtype=np.int32
    )

    fractional_positions = np.empty(
        (frame.num_atoms, 3),
        dtype=np.float64
    )

    for i, atom in enumerate(atom_data):

        frame.types[i] = element_to_type[
            atom["element"]
        ]

        fractional_positions[i] = atom[
            "fractional_position"
        ]

    if isinstance(frame.box, BoxVolume):

        frame.positions = (
            fractional_positions *
            frame.box.dims
        )

    else:

        frame.positions = frame.box.fractional_to_cartesian_positions(
            fractional_positions
        )

    return frame

def read_lammps_log_file(filepath: Path):
    '''
    Read the thermo output from a LAMMPS log file into a pandas DataFrame.
    '''
    with open(filepath, "r") as f:
        lines = f.readlines()

    start_idx = None
    end_idx = None

    for i, line in enumerate(lines):
        if line.startswith("Per MPI rank memory allocation"):
            start_idx = i + 1      # Header starts immediately after
        elif start_idx is not None and line.startswith("Loop time of"):
            end_idx = i            # Stop immediately before this line
            break

    if start_idx is None:
        raise ValueError("Could not find start of thermo output.")
    if end_idx is None:
        raise ValueError("Could not find end of thermo output.")

    return pd.read_csv(
        StringIO("".join(lines[start_idx:end_idx])),
        sep=r"\s+",
        engine="python",
    )