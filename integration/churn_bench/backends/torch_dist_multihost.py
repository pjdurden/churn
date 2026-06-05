from ..transport import Backend

class TorchDistMultiHost(Backend):
    """FUTURE backend: workers on separate hosts via torchrun/elastic over a real network.
    Contract: implement launch() to spawn one Transport per rank across hosts; the Transport
    must provide the same send_pseudograd/recv_response/open_gather/send_response semantics and
    timestamp real network arrival in Gather.poll(). No policy/engine changes required."""
    def launch(self, entry, cfg):
        raise NotImplementedError("multi-host backend not implemented (see docstring contract)")
