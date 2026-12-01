import os
import numpy as np
from collections import deque
from tqdm.auto import tqdm
from concurrent.futures import ProcessPoolExecutor
from MDToolkit.data.objects import Frame, Simulation, InMemorySimulation
from MDToolkit.utils.misc_utils import get_n_even_chunks
from MDToolkit.data.misc_objects import Volume
from scipy.signal import savgol_filter

_readers = None 

def frame_qv_current(frame : Frame, I_vector = [1, 0, 0], ion_spcs : list[str] = None):
    '''
    '''

    vec_idx = I_vector.index(1)

    if vec_idx > 2 or vec_idx < 0:
        raise ValueError("I_vector must be [1, 0, 0], [0, 1, 0], or [0, 0, 1]")

    L = frame.box.dims[vec_idx]
    vs = frame.velocities[:, vec_idx]

    if ion_spcs is not None:
        currents = {}

        for spc in ion_spcs:
            ions_types = [k for k, v in frame.topology.type_mapping.items() if v == spc]
            mask = np.isin(frame.types, ions_types)

            qs = frame.get_charges()[mask]

            currents[spc] = np.sum(qs * vs[mask]) / L

        currents["total"] = sum(currents.values())

    else:
        qs = frame.get_charges()
        currents = {
            "total" : np.sum(qs * vs) / L
        }

    return currents


def _frame_qv_worker(args):
    frames, I_vector, ion_spcs = args

    return [
        (frame.timestep, frame_qv_current(frame, I_vector=I_vector, ion_spcs=ion_spcs))
        for frame in frames
    ]


def qv_current(simulation : InMemorySimulation, I_vector = [1, 0, 0], ion_spcs : list[str] = None, n_workers = os.cpu_count() // 2, batch_size = 2000):
    '''
    '''

    timesteps = []
    currents = {
        spc : [] for spc in ion_spcs
    } if ion_spcs is not None else {}

    currents["total"] = []

    frame_batches = [
        simulation.frames[i : i + batch_size]
        for i in range(0, len(simulation), batch_size)
    ]

    tasks = [
        (frames, I_vector, ion_spcs)
        for frames in frame_batches
    ]

    with ProcessPoolExecutor(max_workers = n_workers) as executor:

        with tqdm(total = len(simulation), desc = "Processing frames", unit = "frames") as pbar:

            for results in executor.map(_frame_qv_worker, tasks):

                for timestep, values in results:
                    timesteps.append(timestep)

                    for spc, value in values.items():
                        currents[spc].append(value)

                pbar.update(len(results))

    return {
        "timesteps" : np.asarray(timesteps),
        **{
            f"{spc}_current" : np.asarray(values)
            for spc, values in currents.items()
        }
    }

def frame_ion_volume_membership(frame : Frame, ion_spcs : list[str], v1 : Volume, v_transition : Volume, v2 : Volume):
    '''
    '''

    ions_types = [k for k, v in frame.topology.type_mapping.items() if v in ion_spcs]

    ion_mask = np.isin(frame.types, ions_types)

    membership = np.column_stack((np.logical_and(ion_mask, v1.contains(frame.positions)), np.logical_and(ion_mask, v_transition.contains(frame.positions)), np.logical_and(ion_mask, v2.contains(frame.positions))))

    return membership

def _initialize_ion_tranlocation_worker(metadata_list, topology):

    global _readers

    _readers = {}

    for metadata in metadata_list:

        reader = metadata["reader"](
            metadata["filepath"],
            topology,
            frame_offsets = metadata["frame_offsets"],
            filesize = metadata["filesize"]
        )

        _readers[metadata["filepath"]] = reader

def _frame_ion_volume_membership_worker(args):
    metadata, idx, ion_spcs, v1, v_transition, v2 = args

    reader = _readers[metadata["filepath"]]

    frame = reader.read_frame(idx)

    return (
        frame.timestep, 
        frame_ion_volume_membership(
        frame,
        ion_spcs=ion_spcs,
        v1=v1,
        v_transition=v_transition,
        v2=v2
    ))

def explicit_volumes_ion_translocation(simulation : Simulation, ion_spcs : list[str], v1 : Volume, v_transition : Volume, v2 : Volume, n_workers = os.cpu_count() // 2):
    '''
    '''
    metadata = simulation.metadata

    if not isinstance(metadata, list):
        metadata = [metadata]

    tasks = [
        (frame_metadata, idx, ion_spcs, v1, v_transition, v2)
        for frame_metadata, idx in simulation.iter_frame_tasks()
    ]

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_initialize_ion_tranlocation_worker,
        initargs=(metadata, simulation.topology)
    ) as executor:

        results = list(
            tqdm(
                executor.map(_frame_ion_volume_membership_worker, tasks, chunksize=500),
                total=len(tasks)
            )
        )

    timesteps, membership = zip(*results)

    timesteps = np.asarray(timesteps)
    membership = np.stack(membership)

    first_frame = simulation[0]

    ion_types = [
        t
        for t, s in first_frame.topology.type_mapping.items()
        if s in ion_spcs
    ]

    ion_mask = np.isin(first_frame.types, ion_types)

    charges = first_frame.get_charges()[ion_mask]

    species = np.array([
        first_frame.topology.type_mapping[t]
        for t in first_frame.types[ion_mask]
    ])

    membership = membership[:, ion_mask, :]

    in_v1 = membership[:, :, 0]
    in_vt = membership[:, :, 1]
    in_v2 = membership[:, :, 2]

    n_frames, n_ions = in_v1.shape

    state = np.zeros(n_ions, dtype=np.int8)

    charge_translocation = np.zeros(n_frames)

    ion_translocations = {
        spc: np.zeros(n_frames, dtype=np.int32)
        for spc in ion_spcs
    }

    # 0 = idle
    # 1 = started in V1
    # 2 = V1 -> VT observed
    # 3 = started in V2
    # 4 = V2 -> VT observed

    for f in range(n_frames):

        state[(state == 0) & in_v1[f]] = 1
        state[(state == 0) & in_v2[f]] = 3

        state[(state == 1) & in_vt[f]] = 2
        state[(state == 3) & in_vt[f]] = 4

        forward = (state == 2) & in_v2[f]
        backward = (state == 4) & in_v1[f]

        charge_translocation[f] = (
            np.sum(charges[forward])
            - np.sum(charges[backward])
        )

        for spc in ion_spcs:

            spc_mask = species == spc

            ion_translocations[spc][f] = (
                np.count_nonzero(forward & spc_mask)
                - np.count_nonzero(backward & spc_mask)
            )

        state[forward | backward] = 0

        state[(state == 2) & in_v1[f]] = 1
        state[(state == 4) & in_v2[f]] = 3

    return {
        "timesteps": np.asarray(timesteps),
        "ion_translocations": ion_translocations,
        "charge_translocation": charge_translocation,
        "cumulative_charge_translocation": np.cumsum(charge_translocation)
    }

def frame_ion_axial_pos(frame : Frame, ion_spcs : list[str], axis = [1, 0, 0]):
    axis_idx = axis.index(1)
    
    ions_types = [k for k, v in frame.topology.type_mapping.items() if v in ion_spcs]
    
    ion_mask = np.isin(frame.types, ions_types)

    ion_pos = frame.positions[ion_mask][:, axis_idx]    

    return ion_pos

def check_ion_translocation(ion_pos_array : np.array, disp_threshold : float, membrane_axial_pos = 0.0, reservoir_threshold = 3.0):

    in_reservoir1 = [ion_pos < (membrane_axial_pos - reservoir_threshold) for ion_pos in ion_pos_array]
    in_reservoir2 = [ion_pos > (membrane_axial_pos + reservoir_threshold) for ion_pos in ion_pos_array]

    translocations = [np.zeros_like(ion_pos) for ion_pos in ion_pos_array]

    axial_displacements = np.diff(ion_pos_array, axis = 0, prepend = ion_pos_array[0:1])
    valid_displacements = np.abs(axial_displacements) < disp_threshold

    for i in range(1, len(translocations)):
        translocations[i][
            ~in_reservoir1[i-1] & in_reservoir1[i] & valid_displacements[i]
        ] = -1

        translocations[i][
            ~in_reservoir2[i-1] & in_reservoir2[i] & valid_displacements[i]
        ] = 1


    return translocations

def _initialize_ion_translocation_worker(metadata_list, topology, ion_spcs, axis):

    global _readers, _ion_spcs, _axis

    _readers = {}
    _ion_spcs = ion_spcs
    _axis = axis

    for metadata in metadata_list:

        reader = metadata["reader"](
            metadata["filepath"],
            topology,
            frame_offsets=metadata["frame_offsets"],
            filesize=metadata["filesize"]
        )

        _readers[metadata["filepath"]] = reader


def _frame_ion_translocation_worker(args):

    filepath, idx = args

    frame = _readers[filepath].read_frame(idx)

    return (
        frame.timestep,
        frame_ion_axial_pos(frame, _ion_spcs, _axis)
    )



def ion_translocation(
    simulation : Simulation,
    ion_spcs : list[str],
    axis = [1, 0, 0],
    membrane_axial_pos = 0.0,
    reservoir_threshold = 3.0,
    displacement_threshold = None,
    n_workers = os.cpu_count() // 2
):
    '''
    Calculate completed ion translocations between two reservoirs.

    A translocation is counted only when an ion moves from one reservoir
    to the opposite reservoir. Movement into the membrane region does not
    count as a translocation.
    '''

    metadata = simulation.metadata

    if not isinstance(metadata, list):
        metadata = [metadata]

    n_frames = sum(len(m["frame_offsets"]) for m in metadata)

    first_frame = simulation[0]

    axis_idx = axis.index(1)

    ion_types = [
        k for k, v in simulation.topology.type_mapping.items()
        if v in ion_spcs
    ]

    ion_mask = np.isin(first_frame.types, ion_types)

    ion_atom_types = first_frame.types[ion_mask]

    species = np.array([
        simulation.topology.type_mapping[t]
        for t in ion_atom_types
    ])

    charges = np.array([
        simulation.topology.charges[t]
        for t in ion_atom_types
    ])

    species_indices = {
        spc: np.flatnonzero(species == spc)
        for spc in ion_spcs
    }

    if displacement_threshold is None:
        displacement_threshold = first_frame.box.dims[axis_idx] * 0.5

    if n_workers is None or n_workers < 1:
        n_workers = 1

    timesteps = np.empty(n_frames, dtype=np.int64)

    ion_translocations = {
        spc: np.zeros(n_frames, dtype=np.int64)
        for spc in ion_spcs
    }

    charge_translocation = np.zeros(n_frames, dtype=float)

    tasks = (
        (frame_metadata["filepath"], idx)
        for frame_metadata, idx in simulation.iter_frame_tasks()
    )

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_initialize_ion_translocation_worker,
        initargs=(metadata, simulation.topology, ion_spcs, axis)
    ) as executor:

        pending = deque()
        max_pending = 2 * n_workers

        for _ in range(max_pending):
            try:
                pending.append(
                    executor.submit(
                        _frame_ion_translocation_worker,
                        next(tasks)
                    )
                )
            except StopIteration:
                break

        previous_positions = None
        last_reservoir = None

        with tqdm(
            total=n_frames,
            desc="Processing frames",
            unit="frames"
        ) as pbar:

            for i in range(n_frames):

                timestep, positions = pending.popleft().result()

                timesteps[i] = timestep

                in_reservoir1 = positions < (
                    membrane_axial_pos - reservoir_threshold
                )

                in_reservoir2 = positions > (
                    membrane_axial_pos + reservoir_threshold
                )

                if previous_positions is None:

                    last_reservoir = np.zeros(len(positions), dtype=np.int8)

                    last_reservoir[in_reservoir1] = -1
                    last_reservoir[in_reservoir2] = 1

                else:

                    valid_displacements = (
                        np.abs(positions - previous_positions)
                        < displacement_threshold
                    )

                    frame_translocations = check_ion_translocation(
                        np.stack((previous_positions, positions)),
                        disp_threshold=displacement_threshold,
                        membrane_axial_pos=membrane_axial_pos,
                        reservoir_threshold=reservoir_threshold
                    )[1]

                    # Only count crossings into the opposite reservoir.
                    completed_translocations = np.zeros(
                        len(positions),
                        dtype=np.int8
                    )

                    completed_translocations[
                        (frame_translocations == 1) &
                        (last_reservoir == -1)
                    ] = 1

                    completed_translocations[
                        (frame_translocations == -1) &
                        (last_reservoir == 1)
                    ] = -1

                    # Update reservoir history.
                    last_reservoir[in_reservoir1] = -1
                    last_reservoir[in_reservoir2] = 1

                    for spc in ion_spcs:

                        indices = species_indices[spc]

                        ion_translocations[spc][i] = np.sum(
                            completed_translocations[indices]
                        )

                    charge_translocation[i] = np.sum(
                        completed_translocations * charges
                    )

                previous_positions = positions

                try:
                    pending.append(
                        executor.submit(
                            _frame_ion_translocation_worker,
                            next(tasks)
                        )
                    )
                except StopIteration:
                    pass

                pbar.update(1)

    cumulative_charge_translocation = np.cumsum(charge_translocation)

    return {
        "timesteps": timesteps,
        "ion_translocations": ion_translocations,
        "charge_translocation": charge_translocation,
        "cumulative_charge_translocation": cumulative_charge_translocation
    }