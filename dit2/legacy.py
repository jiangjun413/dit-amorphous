"""Load a checkpoint that was pickled by the package ``dit``, the predecessor of ``dit2``.

    from dit2.legacy import load_legacy
    model = load_legacy("checkpoints/early_model_graphite_9_sigmaloss_ema.pt")

The class definitions are the same; only the package name changed, so module names are mapped from ``dit`` to ``dit2`` while unpickling.
"""
import pickle
import types

import torch


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "dit" or module.startswith("dit."):
            module = "dit2" + module[3:]
        return super().find_class(module, name)


def load_legacy(path, map_location="cpu"):
    shim = types.ModuleType("dit2_legacy_pickle")
    shim.Unpickler, shim.Pickler = _Unpickler, pickle.Pickler
    shim.load, shim.loads = pickle.load, pickle.loads
    return torch.load(path, map_location=map_location, weights_only=False, pickle_module=shim)
