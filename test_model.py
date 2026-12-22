import torch
from model import Head

torch.manual_seed(0)
h = Head(n_embd=32, head_size=16, block_size=8)
x = torch.randn(2, 8, 32)

out = h(x)
assert out.shape == (2, 8, 16), out.shape
print("shape ok:", out.shape)

x2 = x.clone()
x2[:, 5] = torch.randn(32)                # change token 5 only
out2 = h(x2)
assert torch.allclose(out[:, :5], out2[:, :5], atol=1e-6), "past outputs changed → future is leaking!"
assert not torch.allclose(out[:, 5:], out2[:, 5:]), "positions >=5 should change"
print("causality ok: positions 0-4 unaffected by token 5")

# 3. attention weights: lower-triangular, rows sum to 1
k, q = h.key(x), h.query(x)
wei = (q @ k.transpose(-2, -1) * 16 ** -0.5).masked_fill(h.tril == 0, float("-inf")).softmax(-1)
print("row sums:", wei[0].sum(-1))
print("weights for sequence 0:\n", wei[0].round(decimals=2))

# 4. works with shorter sequences (as during generation)
assert h(torch.randn(1, 3, 32)).shape == (1, 3, 16)
print("short sequence ok")