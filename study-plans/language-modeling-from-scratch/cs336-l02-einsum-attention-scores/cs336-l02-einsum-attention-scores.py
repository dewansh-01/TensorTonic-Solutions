import torch

def attention_scores(q: torch.Tensor, k: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns scores of shape (batch, heads, query_length, key_length).
    """
    B_q, S_q, D_q = q.shape
    B_k, S_k, D_k = k.shape
    d_k = D_q // num_heads

    q_heads = q.view(B_q, S_q, num_heads, d_k).transpose(1, 2)  
    k_heads = k.view(B_k, S_k, num_heads, d_k).transpose(1, 2)  

    scores = torch.einsum("bhqd,bhkd->bhqk", q_heads, k_heads)
    return scores / math.sqrt(d_k)
