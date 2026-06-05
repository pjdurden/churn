from ..transport import Backend

class PCCL(Backend):
    """FUTURE backend: bridge to Prime Intellect prime-diloco/PCCL once it is installable
    (today `pccl` on PyPI is a 0.0.0 placeholder). Same Transport contract as the gloo backend."""
    def launch(self, entry, cfg):
        raise NotImplementedError("PCCL backend not implemented (see docstring contract)")
