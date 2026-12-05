"""Activation storage only: recompute four native blocks; preserve dropout RNG."""
ACTIVE=True
def install(model):
    import torch
    from torch.utils.checkpoint import checkpoint
    if getattr(model.Block,'distill_checkpoint',False):return
    original=model.Block.forward
    def forward(self,x,allowed):
        if ACTIVE and self.training and torch.is_grad_enabled():
            return checkpoint(lambda a,b:original(self,a,b),x,allowed,use_reentrant=False,preserve_rng_state=True)
        return original(self,x,allowed)
    model.Block.forward=forward
    model.Block.distill_checkpoint=True
