def get_model(cfg, rank):
    if cfg.model.kind == "mlp":
        from .mlp import MLPModel
        return MLPModel(cfg, rank)
    from .nanogpt import NanoGPTModel
    return NanoGPTModel(cfg, rank)
