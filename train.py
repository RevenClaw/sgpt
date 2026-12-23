import torch
from data import get_batch, vocab_size, decode, device
from model import BigramLM, SingleHeadLM, MultiHeadLM, MultiHeadFFLM

# ---- hyperparameters ----
batch_size = 32
block_size = 8
max_iters = 5000
eval_interval = 500
eval_iters = 200
learning_rate = 1e-3
n_embd = 32
n_head = 4
model_type = "multihead_ff"   # "bigram" | "singlehead" | "multihead" | "multihead_ff"
# -------------------------

torch.manual_seed(1337)

if model_type == "bigram":
    model = BigramLM(vocab_size)
elif model_type == "singlehead":
    model = SingleHeadLM(vocab_size, n_embd, block_size)
elif model_type == "multihead":
    model = MultiHeadLM(vocab_size, n_embd, n_head, block_size)
elif model_type == "multihead_ff":
    model = MultiHeadFFLM(vocab_size, n_embd, n_head, block_size)
else:
    raise ValueError(f"unknown model_type {model_type}")
model = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
print(f"model: {model_type} | device: {device} | params: {sum(p.numel() for p in model.parameters()):,}")


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, batch_size, block_size)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        print(f"step {step:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    x, y = get_batch("train", batch_size, block_size)
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

start = torch.zeros((1, 1), dtype=torch.long, device=device)   # token 0 = '\n'
print(decode(model.generate(start, max_new_tokens=300)[0].tolist()))
