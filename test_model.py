import math
import torch
from model import Head, MultiHeadAttention, MultiHeadLM

torch.manual_seed(0)


def check_causal(module, x, name):
    """Changing token 5 must not affect outputs 0-4, but must affect outputs 5+."""
    out = module(x)
    x2 = x.clone()
    x2[:, 5] = torch.randn(x.shape[-1])          # change token 5 only
    out2 = module(x2)
    assert torch.allclose(out[:, :5], out2[:, :5], atol=1e-6), f"{name}: future is leaking!"
    assert not torch.allclose(out[:, 5:], out2[:, 5:]), f"{name}: positions >=5 should change"
    print(f"{name}: causality ok")


# ---------------- 1. single Head ----------------
print("=== Head ===")
h = Head(n_embd=32, head_size=16, block_size=8)
x = torch.randn(2, 8, 32)                         # B=2, T=8, C=32

out = h(x)
assert out.shape == (2, 8, 16), out.shape
print("Head: shape ok:", out.shape)

check_causal(h, x, "Head")

k, q = h.key(x), h.query(x)
wei = (q @ k.transpose(-2, -1) * 16 ** -0.5).masked_fill(h.tril == 0, float("-inf")).softmax(-1)
assert torch.allclose(wei.sum(-1), torch.ones(2, 8), atol=1e-6)
print("Head: rows sum to 1")
print("Head: weights for sequence 0:\n", wei[0].round(decimals=2))

assert h(torch.randn(1, 3, 32)).shape == (1, 3, 16)
print("Head: short sequence ok")


# ---------------- 2. MultiHeadAttention ----------------
print("\n=== MultiHeadAttention ===")
mha = MultiHeadAttention(n_embd=32, n_head=4, block_size=8)

out = mha(x)
assert out.shape == (2, 8, 32), out.shape        # same width in and out
print("MHA: shape ok:", out.shape)

assert len(mha.heads) == 4
assert all(hd.key.out_features == 8 for hd in mha.heads)   # head_size = 32 // 4
print("MHA: 4 heads of size 8")

check_causal(mha, x, "MHA")

# heads must have DIFFERENT weights (random init breaks symmetry)
assert not torch.equal(mha.heads[0].query.weight, mha.heads[1].query.weight)
print("MHA: heads have different weights")

n_params = sum(p.numel() for p in mha.parameters())
assert n_params == 4 * 3 * (32 * 8) + (32 * 32 + 32), n_params   # 3072 + 1056
print("MHA: params =", n_params)

assert mha(torch.randn(1, 3, 32)).shape == (1, 3, 32)
print("MHA: short sequence ok")


# ---------------- 3. MultiHeadLM (full model) ----------------
print("\n=== MultiHeadLM ===")
vocab_size, block_size = 65, 8
model = MultiHeadLM(vocab_size, n_embd=32, n_head=4, block_size=block_size)

idx = torch.randint(0, vocab_size, (2, 8))       # fake token ids
targets = torch.randint(0, vocab_size, (2, 8))
logits, loss = model(idx, targets)
assert logits.shape == (2, 8, vocab_size), logits.shape
print("LM: logits shape ok:", logits.shape)

# an untrained model should be close to a uniform guess: -ln(1/65) ≈ 4.17
print(f"LM: initial loss {loss.item():.3f} (uniform guess = {math.log(vocab_size):.3f})")
assert abs(loss.item() - math.log(vocab_size)) < 0.5

logits, loss = model(idx)                         # no targets → no loss
assert loss is None
print("LM: no-target forward ok")

gen = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=20)
assert gen.shape == (1, 21), gen.shape           # longer than block_size → tests cropping
print("LM: generate ok (cropping past block_size works)")


# ---------------- 4. FeedForward ----------------
from model import FeedForward, MultiHeadFFLM

print("\n=== FeedForward ===")
ff = FeedForward(n_embd=32)
out = ff(x)
assert out.shape == (2, 8, 32), out.shape
print("FF: shape ok:", out.shape)

# per-token: changing token 5 must change ONLY output 5 (unlike attention, which also changes 6, 7)
x2 = x.clone()
x2[:, 5] = torch.randn(32)
out2 = ff(x2)
changed = [(out[:, t] - out2[:, t]).abs().max().item() > 1e-6 for t in range(8)]
assert changed == [False] * 5 + [True] + [False] * 2, changed
print("FF: processes each token independently")

n_params = sum(p.numel() for p in ff.parameters())
assert n_params == (32 * 128 + 128) + (128 * 32 + 32), n_params   # 4224 + 4128
print("FF: params =", n_params)

m = MultiHeadFFLM(65, n_embd=32, n_head=4, block_size=8)
logits, loss = m(idx, targets)
assert logits.shape == (2, 8, 65), logits.shape
print(f"MultiHeadFFLM: ok, initial loss {loss.item():.3f}")


# ---------------- 5. Block + BlocksLM ----------------
from model import Block, BlocksLM

print("\n=== Block ===")
blk = Block(n_embd=32, n_head=4, block_size=8)
out = blk(x)
assert out.shape == (2, 8, 32), out.shape
print("Block: shape ok:", out.shape)
check_causal(blk, x, "Block")

# LayerNorm: any input scale -> each token has mean 0, variance 1
ln = torch.nn.LayerNorm(32)
y = ln(torch.randn(2, 8, 32) * 10 + 5)          # wildly scaled input
assert y.mean(-1).abs().max() < 1e-5
assert torch.allclose(y.var(-1, unbiased=False), torch.ones(2, 8), atol=1e-3)
print(f"LayerNorm: per-token mean {y.mean(-1).abs().max():.1e}, var {y.var(-1, unbiased=False).mean():.3f}")

print("\n=== BlocksLM ===")
m = BlocksLM(65, n_embd=32, n_head=4, n_layer=4, block_size=8)
logits, loss = m(idx, targets)
assert logits.shape == (2, 8, 65), logits.shape
assert len(m.blocks) == 4
assert not torch.equal(m.blocks[0].ffwd.net[0].weight, m.blocks[1].ffwd.net[0].weight)  # separate weights per block
n = sum(p.numel() for p in m.parameters())
print(f"BlocksLM: ok, 4 blocks with separate weights, {n:,} params, initial loss {loss.item():.3f}")

gen = m.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=20)
assert gen.shape == (1, 21)
print("BlocksLM: generate ok")


# ---------------- 6. GPT ----------------
from model import GPT

print("\n=== GPT ===")
gpt = GPT(65, n_embd=32, n_head=4, n_layer=4, block_size=8, dropout=0.1)
logits, loss = gpt(idx, targets)
assert logits.shape == (2, 8, 65), logits.shape
print(f"GPT: ok, {sum(p.numel() for p in gpt.parameters()):,} params")

# dropout: train mode is random, eval mode is deterministic
gpt.train()
assert not torch.equal(gpt(idx)[0], gpt(idx)[0]), "train mode should be random (dropout)"
gpt.eval()
assert torch.equal(gpt(idx)[0], gpt(idx)[0]), "eval mode should be deterministic"
print("GPT: dropout active in train(), off in eval()")

# temperature: generation runs at different temperatures
for temp in (0.5, 1.0, 1.5):
    assert gpt.generate(torch.zeros((1, 1), dtype=torch.long), 10, temperature=temp).shape == (1, 11)
print("GPT: generate with temperature ok")

# overfit one batch: a correct model must be able to memorize it
gpt = GPT(65, n_embd=32, n_head=4, n_layer=2, block_size=8, dropout=0.0)
opt = torch.optim.AdamW(gpt.parameters(), lr=3e-3)
xb = torch.randint(0, 65, (4, 8))
yb = torch.randint(0, 65, (4, 8))
for i in range(300):
    _, loss = gpt(xb, yb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print(f"GPT: overfit one batch → loss {loss.item():.4f}")
assert loss.item() < 0.1, "model failed to memorize a single batch: something is broken"

print("\nALL TESTS PASSED")
