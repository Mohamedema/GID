"""Graph inferred deconvolution (GID) of sample-specific protein-protein association networks."""

__version__ = "1.1.0"
LAYERS = ["mrna", "protein", "crispr", "methylation", "cnv"]


def __getattr__(name):
    """gid.GID is loaded on first use so that importing the package does not import PyTorch."""
    if name == "GID":
        from .api import GID
        return GID
    raise AttributeError(f"module 'gid' has no attribute {name!r}")
