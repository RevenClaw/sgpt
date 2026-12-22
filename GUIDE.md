# sgpt: Build a Small GPT from Scratch

The goal is to understand attention and transformers by writing every piece yourself. You'll train a
**character-level GPT** on Tiny Shakespeare. It trains on the **RTX 4060 (8 GB)** GPU in minutes, and
the same code still runs on the CPU, more slowly, when the laptop is on battery and the GPU is off.

**How to use this guide:** take the steps in order. Each step has:
- **Goal**: what you're building and why
- **Do**: the exact actions
- **Check**: a test that must pass before you move on
- **Reference**: a working solution, collapsed. Try it yourself first, then compare.

Commit after every step (`git commit -am "step N"`). Your git history then shows how the model grew.

---

## Final project layout

```
sgpt/
├── GUIDE.md          ← this file
├── data/input.txt    ← Tiny Shakespeare (~1 MB)
├── data.py           ← tokenizer + batching       (Steps 1–2)
├── model.py          ← bigram → full GPT          (Steps 3, 5–9)
├── train.py          ← training loop + eval       (Steps 3, 10)
├── sample.py         ← text generation            (Step 10)
└── playground.ipynb  ← attention experiments      (Steps 4, 11)
```

---

## Step 0: Set up the environment

This project uses the **conda env `sgpt`** (cloned from `irob`). It already has:

| package | version |
|---|---|
| Python | 3.11 |
| torch | 2.6.0+cu124 (CUDA 12.4 build) |
| numpy | 2.4 |
| matplotlib | 3.11 |

**Do:**
```bash
cd ~/projects/sgpt
conda activate sgpt                  # run this in every new terminal before working
pip install jupyter ipykernel        # still missing; needed for playground.ipynb (Steps 4, 11)
git init                             # skip if .git already exists
printf "*.pt\n__pycache__/\n.ipynb_checkpoints/\n" > .gitignore
mkdir -p data
curl -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

> Don't use `pip install torch` here: torch is already in the env, and reinstalling could replace
> the CUDA build. To see what's installed, run `conda list` (or `conda list torch`).
> To save the env so you can recreate it later: `conda env export > environment.yml`.

**Check:**
```bash
which python   # should be ~/miniconda3/envs/sgpt/bin/python
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expect: 2.6.0+cu124 True NVIDIA GeForce RTX 4060 Laptop GPU
wc -c data/input.txt    # must be exactly 1115394
```
If the size is smaller, the download was cut off (it happens on flaky Wi-Fi). Delete the file and
download it again with `curl -fL --retry 5 -o data/input.txt <url>`. Don't resume with `curl -C -`:
that can stitch together mismatched pieces.

> **Laptop note:** the GPU uses Hybrid-Auto mode, so it disappears on battery. Plug in and check
> `nvidia-smi` before training. If it shows "No devices were found" while plugged in, rebind the
> driver or reboot plugged in. To stop this for good, set BIOS → GPU Working Mode to **Hybrid**.

> **No Jupyter?** You can do Steps 4 and 11 in a plain `playground.py` instead. Save plots with
> `plt.savefig("attn.png")`.

---

## Step 1: Tokenizer (characters to integers)

**Goal:** a neural net works on numbers, so map each unique character to an integer id.

**Do:** in `data.py`:
1. Read `data/input.txt`.
2. Build `chars = sorted(set(text))`. `vocab_size = len(chars)` should be 65.
3. Build `stoi` (char→int) and `itos` (int→char) dictionaries.
4. Write `encode(str) -> list[int]` and `decode(list[int]) -> str`.
5. Encode the whole text into a `torch.long` tensor `data`.
6. Split it: first 90% is `train_data`, last 10% is `val_data`.

**Check:**
```python
assert decode(encode("hello there")) == "hello there"
print(vocab_size, data.shape)   # 65, torch.Size([1115394])
```

**Think:** GPT-2 uses BPE (subword) tokens instead of characters. What do characters gain you
(a tiny vocabulary) and what do they cost (longer sequences)?

<details><summary>Reference</summary>

```python
import torch

with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join(itos[i] for i in l)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
```
</details>

---

## Step 2: Batching (the core idea of next-token prediction)

**Goal:** understand that **one chunk of length T holds T training examples**. For a chunk
`x = data[i : i+T]`, the targets are `y = data[i+1 : i+T+1]`. At position `t`, the model sees
`x[0..t]` and must predict `y[t]`.

**Do:** add `get_batch(split, batch_size, block_size)` to `data.py`. It should:
1. Pick `batch_size` random start indices.
2. Stack the chunks into `x` of shape `(B, T)` and the shifted chunks into `y` of shape `(B, T)`.
3. Move both to the device: put `device = "cuda" if torch.cuda.is_available() else "cpu"` at the
   top of `data.py`, and `return x.to(device), y.to(device)`.

> **GPU rule #1:** the model and every tensor it touches must be on the same device. If they aren't,
> you get `Expected all tensors to be on the same device`.

**Check:** print the examples in one row:
```python
x, y = get_batch("train", 4, 8)
for t in range(8):
    print(f"context {x[0,:t+1].tolist()} -> target {y[0,t].item()}")
```
You should see 8 context→target pairs, with the context growing by one token each line.

<details><summary>Reference</summary>

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

def get_batch(split, batch_size, block_size):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
```
</details>

---

## Step 3: Bigram baseline and training loop

**Goal:** get the whole pipeline (model → loss → optimizer → sampling) working with the simplest
possible model. Each token predicts the next token from **itself alone**, with no context. Later
steps only change the model.

**Do:**
1. In `model.py`, write `BigramLM(nn.Module)`:
   - `self.token_emb = nn.Embedding(vocab_size, vocab_size)`: each row holds the logits for the next char
   - `forward(idx, targets=None)` returns `(logits, loss)`. `logits` has shape `(B, T, C)`. For
     `F.cross_entropy`, reshape logits to `(B*T, C)` and targets to `(B*T,)`.
   - `generate(idx, max_new_tokens)`: repeatedly take the logits at the **last** position,
     apply softmax, call `torch.multinomial`, and append the sampled token.
2. In `train.py`, write the training loop:
   - `model = BigramLM(vocab_size).to(device)`: moves all parameters (and, later, buffers) to the GPU
   - `optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)`
   - loop: `get_batch` → `forward` → `optimizer.zero_grad(set_to_none=True)` → `loss.backward()` → `optimizer.step()`
   - `estimate_loss()`: average over ~200 batches for train and val, inside `@torch.no_grad()` and `model.eval()`.
3. Train for 5000 steps with batch 32 and block 8.

**Check:**
- **Loss at step 0 ≈ 4.17** (= −ln(1/65), a uniform guess). If yours is much higher, your init is off.
- Final val loss ≈ **2.5**.
- The generated text looks like Shakespeare-ish gibberish: "Thy th m ase ARD:".

<details><summary>Reference</summary>

```python
# model.py
import torch, torch.nn as nn
from torch.nn import functional as F

class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_emb(idx)                      # (B,T,C)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)   # (B,C)
            nxt = torch.multinomial(probs, 1)             # (B,1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
```
```python
# train.py
import torch
from data import get_batch, vocab_size, decode, device
from model import BigramLM

torch.manual_seed(1337)
batch_size, block_size, max_iters, eval_interval, lr = 32, 8, 5000, 500, 1e-3
model = BigramLM(vocab_size).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=lr)

@torch.no_grad()
def estimate_loss(iters=200):
    model.eval(); out = {}
    for split in ("train", "val"):
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(split, batch_size, block_size)
            losses[k] = model(x, y)[1].item()
        out[split] = losses.mean().item()
    model.train(); return out

for it in range(max_iters):
    if it % eval_interval == 0:
        l = estimate_loss(); print(f"step {it}: train {l['train']:.4f} val {l['val']:.4f}")
    x, y = get_batch("train", batch_size, block_size)
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

start = torch.zeros((1, 1), dtype=torch.long, device=device)   # new tensors: create ON the device
print(decode(model.generate(start, 300)[0].tolist()))
```
</details>

---

## Step 4: The key idea, weighted averaging of the past (in a notebook)

**Goal:** before writing attention, understand the trick behind it. Each token should gather
information from the tokens before it, **and never from the tokens after it**. The simplest version
is to average all previous token vectors. You can compute that as **one matrix multiply**.

**Do:** in `playground.ipynb`, with `B, T, C = 4, 8, 2` and `x = torch.randn(B, T, C)`, compute
`xbow[b, t] = mean(x[b, :t+1])` in three ways:

1. **Loops:** a double for-loop.
2. **Matrix multiply:** `wei = torch.tril(torch.ones(T, T))`, `wei = wei / wei.sum(1, keepdim=True)`, `xbow2 = wei @ x`.
3. **Softmax:**
   ```python
   tril = torch.tril(torch.ones(T, T))
   wei = torch.zeros(T, T).masked_fill(tril == 0, float('-inf'))
   wei = F.softmax(wei, dim=-1)
   xbow3 = wei @ x
   ```

**Check:** `torch.allclose(xbow, xbow2, atol=1e-6)` and `torch.allclose(xbow, xbow3, atol=1e-6)` are both `True`.
(Use `atol=1e-6`: the loop and the matmul add the numbers in a different order, so float32 rounding
differs by about 1e-8. With the default tolerance, values near 0 can fail even though the code is correct.
Never compare floats with `==`.) Print
`wei` and confirm it's lower-triangular with rows summing to 1.

**Think:** version 3 is the key one. Right now `wei` starts as zeros, so every token weighs every
past token equally. **Attention replaces those zeros with data-dependent scores**: how much token
*t* cares about token *s*. The `-inf` mask makes the model causal (no peeking at the future).

---

## Step 5: One self-attention head

**Goal:** make those weights depend on the data. Every token produces three vectors:
- **Query** `q`: "what am I looking for?"
- **Key** `k`: "what do I contain?"
- **Value** `v`: "what I'll share if you attend to me"

The affinity between token *t* and token *s* is `q_t · k_s`. The output is a weighted sum of the values:

$$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + \text{mask}\right) V$$

**Do:** in `model.py`, write `Head(nn.Module)` with arguments `n_embd, head_size, block_size, dropout`:
1. Three `nn.Linear(n_embd, head_size, bias=False)` layers: `key`, `query`, `value`.
2. `self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))`. A buffer is not a parameter.
3. In `forward(x)`, with `x` of shape `(B,T,C)`, annotate the shape of **every** line:
   - `k = self.key(x)` and `q = self.query(x)`: `(B,T,hs)`
   - `wei = q @ k.transpose(-2,-1) * head_size**-0.5`: `(B,T,T)`
   - `wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf'))`
   - `wei = F.softmax(wei, dim=-1)`, then dropout
   - `out = wei @ self.value(x)`: `(B,T,hs)`

**Check:** write these tests and keep them in a file such as `test_model.py`:
```python
h = Head(n_embd=32, head_size=16, block_size=8, dropout=0.0)
x = torch.randn(2, 8, 32)
assert h(x).shape == (2, 8, 16)

# Causality test: changing a FUTURE token must not change past outputs.
x2 = x.clone(); x2[:, 5] = torch.randn(32)
assert torch.allclose(h(x)[:, :5], h(x2)[:, :5])
assert not torch.allclose(h(x)[:, 5:], h(x2)[:, 5:])
```

**Think: why scale by `1/√head_size`?** Try `q, k = torch.randn(1000, 64), torch.randn(1000, 64)`
and print `(q @ k.T).var()` with and without the scale. Without it the variance is about 64. Softmax
of large values turns almost one-hot, gradients vanish, and each token attends to a single
neighbor.

<details><summary>Reference</summary>

```python
class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k, q = self.key(x), self.query(x)                          # (B,T,hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5        # (B,T,T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = self.dropout(F.softmax(wei, dim=-1))
        return wei @ self.value(x)                                 # (B,T,hs)
```
</details>

---

## Step 6: Multi-head attention

**Goal:** run several heads in parallel so each one can learn a different kind of relationship
(for example: the previous character, a vowel, the start of the word). Concatenate their outputs
and project back to `n_embd`.

**Do:** write `MultiHeadAttention(n_embd, n_head, block_size, dropout)`:
- `head_size = n_embd // n_head`
- `self.heads = nn.ModuleList([Head(...) for _ in range(n_head)])`
- `self.proj = nn.Linear(n_embd, n_embd)` and a dropout layer
- `forward`: `torch.cat([h(x) for h in self.heads], dim=-1)` → proj → dropout

**Check:** the output shape equals the input shape `(B,T,n_embd)`. The causality test from Step 5 still passes.

**Stretch (do it after Step 10 works):** rewrite this as **one batched module**. Use a single
`nn.Linear(n_embd, 3*n_embd)`, reshape to `(B, n_head, T, hs)`, and do all heads in one matmul. This
is how real implementations work. Check that it gives the same loss curve.

<details><summary>Reference</summary>

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        hs = n_embd // n_head
        self.heads = nn.ModuleList([Head(n_embd, hs, block_size, dropout) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))
```
</details>

---

## Step 7: Feed-forward network

**Goal:** attention is **communication** between tokens. The MLP is **computation**: each token
processes, on its own, what it just gathered.

**Do:** write `FeedForward(n_embd, dropout)`: `Linear(n_embd, 4*n_embd)` → `GELU` (or ReLU) → `Linear(4*n_embd, n_embd)` → `Dropout`.

**Check:** the output shape equals the input shape.

---

## Step 8: Transformer block (residuals and LayerNorm)

**Goal:** stack communication and computation, and keep deep networks trainable.
- **Residual connections** (`x = x + f(x)`) give gradients a direct path back to the input.
- **LayerNorm** keeps each token's activations at a sensible scale. Use **pre-norm**, as in GPT-2:
  normalize *before* each sublayer.

**Do:** write `Block(n_embd, n_head, block_size, dropout)`:
```python
x = x + self.sa(self.ln1(x))
x = x + self.ffwd(self.ln2(x))
```

**Check:** the shapes are preserved. Stack 4 blocks in `nn.Sequential` and confirm a forward pass runs.

<details><summary>Reference (Steps 7–8)</summary>

```python
class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
```
</details>

---

## Step 9: The full GPT model

**Goal:** combine everything. Attention has **no built-in sense of order**: it treats its input as
an unordered set. So you add a learned **position embedding**.

**Do:** write `GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout)`:
1. `token_emb = nn.Embedding(vocab_size, n_embd)` and `pos_emb = nn.Embedding(block_size, n_embd)`
2. `blocks = nn.Sequential(*[Block(...) for _ in range(n_layer)])`
3. `ln_f = nn.LayerNorm(n_embd)` and `lm_head = nn.Linear(n_embd, vocab_size)`
4. `forward(idx, targets)`:
   `x = token_emb(idx) + pos_emb(torch.arange(T, device=idx.device))` → blocks → ln_f → lm_head → logits, plus the loss as in Step 3
5. `generate`: same as the bigram, but **crop the context** to the last `block_size` tokens
   (`idx[:, -block_size:]`). The position table only has `block_size` rows.
6. Print the parameter count: `sum(p.numel() for p in model.parameters())`.

**Check:**
- Initial loss ≈ 4.17 (or a bit higher).
- **Overfit test:** train on **one fixed batch** for 200 steps. The loss should fall close to 0. If
  it doesn't, there's a bug. This is the most useful debugging check in deep learning.

<details><summary>Reference</summary>

```python
class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        logits = self.lm_head(self.ln_f(self.blocks(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B*T, -1), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
```
</details>

---

## Step 10: Train the real model

**Do:** in `train.py`, swap `BigramLM` for `GPT`. **Start with the small config** to check that
everything works, then switch to the GPU config:

| hyperparameter | small (debug / CPU) | **GPU (RTX 4060)** |
|---|---|---|
| `batch_size` | 32 | 64 |
| `block_size` | 64 | 256 |
| `n_embd` | 128 | 384 |
| `n_head` | 4 | 6 (head_size 64) |
| `n_layer` | 4 | 6 |
| `dropout` | 0.1 | 0.2 |
| `lr` (AdamW) | 1e-3 | 3e-4 |
| `max_iters` | 5000 | 5000 |
| params / time | ~0.8M, ~1 min on the GPU | ~10.8M, ~5–15 min |
| expected val loss | ~1.7–1.9 | **~1.48** |

Also:
- Save the trained weights: `torch.save(model.state_dict(), "ckpt.pt")` (add `*.pt` to `.gitignore`).
- Write `sample.py`: build the model, load the weights with
  `torch.load("ckpt.pt", map_location=device)` (so a checkpoint trained on the GPU also loads on the
  CPU), and generate 500 characters. Accept a `--temperature` argument.
- Watch the GPU while it trains: `watch -n1 nvidia-smi` in another terminal.

**Check:**
- Val loss reaches **about 1.7–1.9** (the bigram got about 2.5).
- The samples have real words, character names, line breaks and dialogue structure.
- If train loss is far below val loss, you're overfitting. Raise dropout or shrink the model.

**GPU tips:**
- `.item()` makes the CPU wait for the GPU to finish. Only call it during evaluation and logging, not every step.
- For plots or numpy, move tensors back first: `t.detach().cpu().numpy()`. You'll need this in Step 11.
- If you see `CUDA out of memory`, lower `batch_size` or `block_size`.
- **Speedups** (try them after the basic model works, and compare the time per step):
  ```python
  torch.set_float32_matmul_precision("high")                      # TF32 matmuls
  with torch.autocast(device_type="cuda", dtype=torch.bfloat16):  # mixed precision forward
      logits, loss = model(x, y)
  model = torch.compile(model)                                    # kernel fusion
  ```
- To time GPU code correctly, call `torch.cuda.synchronize()` before reading the clock. GPU calls return before the work is done.

---

## Step 11: Experiments that build intuition (the most important step)

Run each one, write down the result in one sentence, and commit your notes in `NOTES.md`:

1. **Visualize attention.** Return `wei` from a head (or store it as `self.last_wei`). Feed in a
   line of text and plot the `(T,T)` matrix per head with `plt.imshow`. What does each head look at?
2. **Remove the causal mask.** Train loss falls very fast, then generation fails. Why? (The model
   cheats by reading the answer.)
3. **Remove the position embedding.** How much worse is the loss? What does the model still learn
   without order?
4. **Remove the `1/√d` scaling.** Compare the early training curves and the entropy of the attention
   weights.
5. **Remove the residuals, or the LayerNorm,** with `n_layer=8`. Does it still train?
6. **One head of size 128 vs. 4 heads of size 32.** Same parameter count. Which is better?
7. **Temperature.** Sample at 0.5, 1.0 and 1.5. Describe how the output changes.
8. **Scaling.** Double `n_layer`, then double `n_embd`, then double `block_size`. Which helps val loss most per extra minute of training?

---

## Step 12: Stretch goals (toward a real GPT)

Take these in roughly this order:
- [ ] Batched multi-head attention (Step 6 stretch), then compare against `F.scaled_dot_product_attention(q, k, v, is_causal=True)`
- [ ] **Weight tying:** `self.lm_head.weight = self.token_emb.weight`
- [ ] GPT-2 style init: `normal(0, 0.02)`, with the residual projections scaled by `1/√(2·n_layer)`
- [ ] Learning-rate warmup plus a cosine decay schedule; gradient clipping (`clip_grad_norm_(…, 1.0)`)
- [ ] **KV cache** in `generate`, so you don't recompute the keys and values of past tokens
- [ ] Top-k / top-p sampling
- [ ] Replace the char tokenizer with a BPE tokenizer you write yourself (or `tiktoken`)
- [ ] Load real GPT-2 (124M) weights into your own architecture and check it reproduces the logits of Hugging Face `transformers`

---

## Reading to go with the steps

- *Attention Is All You Need* (Vaswani et al., 2017): read Section 3 after Step 6
- Andrej Karpathy, "Let's build GPT: from scratch, in code, spelled out" (YouTube), which this guide's order follows; and his `nanoGPT` repo for Step 12
- Jay Alammar, "The Illustrated Transformer", for diagrams of Q/K/V
- Anthropic, "A Mathematical Framework for Transformer Circuits", after Step 11, for a deeper view of what heads learn

## Shape cheat sheet

| symbol | meaning | small config (GPU config) |
|---|---|---|
| B | batch size | 32 (GPU config: 64) |
| T | sequence length (≤ block_size) | 64 (256) |
| C | n_embd | 128 (384) |
| nh | n_head | 4 (6) |
| hs | head_size = C / nh | 32 (64) |

`idx (B,T)` → embeddings `(B,T,C)` → per head: `q,k,v (B,T,hs)` → `wei (B,T,T)` → `out (B,T,hs)` →
concat `(B,T,C)` → after the blocks `(B,T,C)` → `logits (B,T,vocab)`
