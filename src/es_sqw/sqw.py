# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024 Scipp contributors (https://github.com/scipp)

from __future__ import annotations

# import h5py
# import numpy
# import scippnexus
# from scipp import DataArray
from .types import EnBins, NormWavelengthEvents, QxBins, QyBins, QzBins, SqwFileName
from ess.spectroscopy.types import EnergyData, SampleRun, WavelengthMonitor, FrameMonitor3


def _energy_to_wavenumber(energy):
    from scipp import sqrt
    from scipp.constants import hbar, neutron_mass

    return (sqrt(2 * energy * neutron_mass) / hbar).to(unit='1/angstrom')


def _incident_energy_to_incident_wavenumber(incident_energy):
    return _energy_to_wavenumber(incident_energy)


def _final_energy_to_final_wavenumber(final_energy):
    return _energy_to_wavenumber(final_energy)


def _angles_to_table_coordinate_q(
    #incident_wavenumber, final_wavevector, theta, phi, psi
    incident_wavenumber, final_wavevector, psi
):
    from scipp import vector
    from scipp.spatial import rotations_from_rotvecs

    y = vector([0, 1.0, 0])
    z = vector([0, 0, 1.0])
    # r_theta = rotations_from_rotvecs(theta * y)
    # r_phi = rotations_from_rotvecs(phi * z)
    r_psi = rotations_from_rotvecs(psi * y)  # opposite sense to a3
    ki = incident_wavenumber * (r_psi *  z)
    # kf = final_wavenumber * (r_psi * r_phi * r_theta * z)
    kf = r_psi * final_wavevector
    q = ki - kf
    # return {
    #     'table_momentum_x': q.fields.x,
    #     'table_momentum_y': q.fields.y,
    #     'table_momentum_z': q.fields.z,
    # }
    return q


def to_sqw(
    events: EnergyData[SampleRun],
    monitor: WavelengthMonitor[SampleRun, FrameMonitor3],
    # filepath: SqwFileName,
    # qx_bins: QxBins[SampleRun],
    # qy_bins: QyBins[SampleRun],
    # qz_bins: QzBins[SampleRun],
    # en_bins: EnBins[SampleRun],
):
    """Take events, which have been binned in incident wavelength and have monitor
    counts per bin, and output one SQW file

    Parameters
    ----------
    events: scipp.DataArray
        The events binned in (setting, event_id, incident_wavelength) with
        at least 'incident_wavelength', 'a3', 'a4', 'final_wavevector' bin coordinates.
        The events and the bins must also have an 'incident_wavelength' coordinate.
    monitor: scipp.DataArray
        The monitor counts per bin, grouped in ('a3', 'a4')
    filepath: str | Path
        The path and filename at which to write the output SQW file object.
    qx_bins: scipp.Variable
        Bin boundaries used to construct the SQW grid
    qy_bins: scipp.Variable
        Bin boundaries used to construct the SQW grid
    qz_bins: scipp.Variable
        Bin boundaries used to construct the SQW grid
    en_bins: scipp.Variable
        Bin boundaries used to construct the SQW grid

    Returns
    -------
    :
        The filepath at which the SQW output is stored, which could have e.g.,
        '.sqw' appended if the input is extensionless.
    """

    # Todo: Proceed according to the following steps
    #   0. Assume that the wavelength binning _is_ the energy transfer binning we want
    #   1. Convert the input to have (Qx, Qy, Qz, En) per event
    #   2. Add the missing observations to the event list
    #   3. Histogram to get (<Qx>, <Qy>, <Qz>, <En>, 𝚺 signal, 𝚺 normalization, ...)
    #      observations per (setting, detector, incident_wavelength)
    #   4. Assign a 'run number' based on the setting value
    #   5. Find the limits of the hypercube based on events or input bins(?)
    #   6. Bin the observations list by (qx_bins, qy_bins, qz_bins, en_bins)
    #   7. Write this binned observation data to the SQW file
    import scipp as sc

    from .utils import add_null_observations, no_edges, vector_safe_is_edges
    from ess.spectroscopy.indirect.conversion import energy_transfer
    from ess.spectroscopy.indirect.io import _lambda_to_ei

    observations = events.copy()
    ef = events.coords['final_energy']
    observations *= sc.sqrt(events.bins.coords['incident_energy'] / ef)
    targets = [
        'energy_transfer',
        'incident_energy',
        'incident_wavelength',
        'incident_wavenumber',
        'final_energy',
        'final_wavenumber',
        'final_wavevector',
        'sample_table_momentum_transfer',
        # 'table_momentum_x',
        # 'table_momentum_y',
        # 'table_momentum_z',
    ]
    for coord in [x for x in events.bins.coords if x not in targets]:
        del observations.bins.coords[coord]

    graph = {
        'incident_energy': _lambda_to_ei,
        'energy_transfer': energy_transfer,
        'psi': lambda a3: -a3,
        'incident_wavenumber': _incident_energy_to_incident_wavenumber,
        'final_wavenumber': _final_energy_to_final_wavenumber,
        # (
        #     'table_momentum_x',
        #     'table_momentum_y',
        #     'table_momentum_z',
        # )
        'sample_table_momentum_transfer'
        : _angles_to_table_coordinate_q,
    }

    with_null_events = add_null_observations(observations, targets, graph)

    # this renaming depends on the behaviour of transform_coords below ... be careful
    normalize_by = sc.values(monitor).rename_dims(
        incident_wavelength='incident_energy',
        a3='sample_table_momentum_transfer',
    )

    observations = with_null_events.hist().transform_coords(targets, graph=graph)

    # convert any remaining bin-edge coordinates
    edges = [x for x in observations.dims if vector_safe_is_edges(observations, x)]
    if edges:
        coords = {k: no_edges(v, edges) for k, v in observations.coords.items()}
        observations.coords.update(coords)

    if observations.variances is None:
        observations.variances = observations.values
    observations.variances[observations.values == 0] = 1

    # The same normalization constant _does_ potentially apply to multiple observations
    # Since we are calculating scattering probabilities based on simultaneous
    # observations relative to the neutron flux present in a single beam.
    # This broadcast is explicitly disallowed by scipp -- doi.org/10.3233/JNR-220049 --
    # but here we have already dropped the normalization variances and want to keep
    # those from the observations only:
    data = observations.data / sc.broadcast(normalize_by.data, sizes=observations.data.sizes)

    return with_null_events, sc.DataArray(data=data, coords=observations.coords)


def make_ix_experiments(observations):
    # from scippneutron.io.sqw import SqwIXExperiment
    ...
