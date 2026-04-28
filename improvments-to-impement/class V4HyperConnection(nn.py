class V4HyperConnection(nn.Module):
    """
    Manifold-Constrained Hyper-Connection (mHC)
    Replaces standard x + f(x) to stabilize deep latent loops.
    """
    def __init__(self, dim, alpha=0.01):
        super().__init__()
        self.manifold_projector = nn.LayerNorm(dim)
        self.alpha = alpha # Constrained scaling factor

    def forward(self, x, latent_delta):
        # f(x) is constrained to the manifold of x
        constrained_delta = self.manifold_projector(latent_delta)
        return x + (self.alpha * constrained_delta)