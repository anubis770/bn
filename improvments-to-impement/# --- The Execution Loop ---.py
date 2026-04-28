# --- The Execution Loop ---
h_state = initial_embedding
for loop in range(MAX_LOOPS):
    h_state, turb = lti_reasoning_step(h_state, summary_input, full_kv)
    
    # ACT Halting: Exit if brain has stabilized (converged)
    if turb < 0.001:
        print(f"✅ Convergence reached at loop {loop}. Exiting.")
        break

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