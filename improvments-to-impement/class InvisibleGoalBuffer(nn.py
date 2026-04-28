class InvisibleGoalBuffer(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # This is your "Post-it" - 1 vector that stays put
        self.persistent_goal = nn.Parameter(torch.randn(1, 1, d_model))

    def forward(self, x):
        # x are your tokens [Batch, Seq, Dim]
        
        # 1. We create a 'Reasoning Gate'
        # This decides if the model should look at the post-it note
        gate = torch.sigmoid(torch.mean(x, dim=1, keepdim=True)) 
        
        # 2. Add the goal as a 'Bias' that only activates if needed
        # It's 'invisible' because we use a very small scale initially
        # The model learns to 'dial it up' when it needs its goals
        invisible_influence = self.persistent_goal * gate
        
        return x + (invisible_influence * 0.01) # Low initial impact to prevent corruption
class LatentWriteHead(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.updater = nn.GRUCell(d_model, d_model)

    def forward(self, current_post_it, latent_thought, write_signal):
        # write_signal is a probability (0.0 to 1.0)
        # If the AI is 'sure' it wants to update its goal:
        if write_signal > 0.8:
            # Use GRU logic to 'merge' the new thought into the old goal
            new_post_it = self.updater(latent_thought, current_post_it)
            return new_post_it
        return current_post_it