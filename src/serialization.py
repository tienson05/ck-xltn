"""Compatibility loader for model artifacts written before package reorganization."""

import pickle


LEGACY_MODULES = {
    "gmm": "src.gmm",
    "gmm_hmm": "src.gmm_hmm",
    "hmm": "src.hmm",
    "model_training": "src.model_training",
    "speech_hmm": "src.speech_hmm",
}


class ProjectUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        module = LEGACY_MODULES.get(module, module)
        return super().find_class(module, name)


def load_project_pickle(source):
    return ProjectUnpickler(source).load()
