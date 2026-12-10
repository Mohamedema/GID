"""gidx: read and analyse the results of a GID run, without PyTorch."""
from . import export, stats
from .model import GIDModel, gid_model

__version__ = "0.1.0"

__all__ = ["GIDModel", "gid_model", "stats", "export", "plot", "__version__"]


def __getattr__(name):
    # matplotlib is imported only when the plots are used
    if name == "plot":
        import importlib
        return importlib.import_module(".plot", __name__)
    raise AttributeError(f"module 'gidx' has no attribute {name!r}")
