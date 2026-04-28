
def lti_reasoning_step(h_t, e_summary, hca_compressed_kv):
    # 1. Standard LTI Update using the "Summary" (HCA)
    # A is your stable Diag(-exp(log_A)) matrix
    h_next = torch.matmul(A, h_t) + torch.matmul(B, e_summary)
    
    # 2. Calculate "Thinking Turbulence" (Residual Error)
    # How much did the brain state change?
    turbulence = torch.norm(h_next - h_t)
    
    # 3. The Uncertainty Trigger Logic
    uncertainty_threshold = 0.05 # Tune this based on your 3B testing
    
    if turbulence > uncertainty_threshold:
        # Brain is still "turbulent" - we need high-resolution facts!
        print("🌀 Uncertainty High: Triggering Deeper Look...")
        
        # Trigger the HCA Expansion (The Deeper Look)
        e_detailed = hca_layer.deeper_look(hca_compressed_kv, h_next)
        
        # Re-run the loop with the REAL data
        h_next = torch.matmul(A, h_t) + torch.matmul(B, e_detailed)
        
    return h_next, turbulence