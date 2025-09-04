from typing import NewType
from scipp import DataArray, Variable
import sciline
from ess.spectroscopy.types import RunType

def make_scipp_named_typer(scipp_type):
    def typer(named: str) -> type[scipp_type]:
        return NewType(named, scipp_type)

    return typer


variable_type = make_scipp_named_typer(Variable)
data_array_type = make_scipp_named_typer(DataArray)

NormWavelengthEvents = data_array_type('NormWavelengthEvents')

SqwFileName = NewType('SqwFileName', str)

class QxBins(sciline.Scope[RunType, DataArray], DataArray): ...
class QyBins(sciline.Scope[RunType, DataArray], DataArray): ...
class QzBins(sciline.Scope[RunType, DataArray], DataArray): ...
class EnBins(sciline.Scope[RunType, DataArray], DataArray): ...
