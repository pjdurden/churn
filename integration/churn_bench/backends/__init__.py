def get_backend(name: str, **kw):
    if name == "gloo_single_node":
        from .gloo_single_node import GlooSingleNode
        return GlooSingleNode(**kw)
    if name == "local_inproc":
        from .local_inproc import LocalInProc
        return LocalInProc(**kw)
    raise ValueError(f"unknown backend {name}")
