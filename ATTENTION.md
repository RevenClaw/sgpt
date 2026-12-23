# How Attention Works: from a Single Head to Multi-Head, through the sgpt Code

This file follows **one batch of text** through `model.py`, from token ids to the loss, and explains
the attention mechanism along the way. Line numbers refer to the current `model.py`.

---

## 0. The problem attention solves

In the bigram model (Step 3), each position sees **only its own character**:

```
"the "  → the 'e' predicts from 'e' alone
"Rome"  → the 'e' predicts from 'e' alone     ← same prediction, though the context is different
```

To predict well, the `'e'` in `"Rome"` should know that `R`, `o` and `m` came before it.
**Attention lets each position collect information from earlier positions.** It decides *how much*
to take from each one, based on what the tokens contain.

There's one hard rule: **a position may never see later positions.** At training time, position *t*
must predict token *t+1*. If it could see token *t+1*, it would copy the answer and learn nothing.

---

## 1. The whole pipeline at a glance (`MultiHeadLM`)

```
idx (B,T)                       token ids, e.g. [[58,46,43,1], ...]
   │
   ├─ token_emb ──▶ (B,T,C)     "what each token is"            line 85, 92
   ├─ pos_emb   ──▶ (T,C)       "where each token sits"         line 86, 92
   ▼   add
x (B,T,C)                       one vector per token, aware of identity and position
   │
   ▼  MultiHeadAttention        tokens exchange information     line 87, 93
   │    ├─ Head 1 ─┐
   │    ├─ Head 2 ─┤  each (B,T,hs)
   │    ├─ Head 3 ─┤
   │    └─ Head 4 ─┘
   │    concat → (B,T,C) → proj → dropout
   ▼
x (B,T,C)                       each token's vector now holds information from its past
   │
   ▼  lm_head (Linear C→vocab)                                  line 88, 94
logits (B,T,65)                 scores for the next character at every position
   │
   ▼  cross_entropy vs targets                                  line 97
loss (one number)
```

The running sizes in this file: **B=32** sequences, **T=8** tokens each, **C = n_embd = 32**,
**n_head=4**, **hs = head_size = 8**, **vocab = 65**.

---

## 2. Stage 1: embeddings (lines 85–86, 92)

```python
self.token_emb = nn.Embedding(vocab_size, n_embd)   # (65, 32) table
self.pos_emb   = nn.Embedding(block_size, n_embd)   # (8, 32) table
x = self.token_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
```

| piece | shape | meaning |
|---|---|---|
| `idx` | (B,T) = (32,8) | integer token ids |
| `token_emb(idx)` | (32,8,32) | each id replaced by its learned 32-number row: **what** the token is |
| `torch.arange(T)` | (8,) | `[0,1,2,...,7]`, the position numbers |
| `pos_emb(arange)` | (8,32) | a learned 32-number row per position: **where** the token is |
| sum `x` | (32,8,32) | broadcasting adds the same 8 position vectors to each of the 32 sequences |

**Why positions?** Attention on its own treats its input as an **unordered set**: it compares vectors
and doesn't know which one came first. Adding a position vector makes `'e' at position 3` differ from
`'e' at position 0`, so order can affect the result.

After this, each token is a 32-number vector, and the vectors haven't interacted yet.

---

## 3. Stage 2: inside one attention head (`Head`, lines 5–25)

This is the core of the mechanism.

### 3.1 The intuition: queries, keys and values

Every token turns its vector into three smaller vectors, each with its own learned weights:

| vector | the question it answers | analogy (a library) |
|---|---|---|
| **query** `q` | "what am I looking for?" | the search you type in |
| **key** `k` | "what do I contain?" (how I can be found) | each book's catalog label |
| **value** `v` | "what I'll hand over if you pick me" | the book's contents |

Token *t* compares its **query** with every earlier token's **key**. If they match, the score is high
and *t* takes more of that token's **value**.

Nothing tells the network what to look for. Training adjusts the query, key and value weights until
the scores pick out useful tokens. For example, one head might learn "find the most recent vowel".

### 3.2 The layers (`__init__`, lines 7–13)

```python
self.key   = nn.Linear(n_embd, head_size, bias=False)   # 32 → 8
self.query = nn.Linear(n_embd, head_size, bias=False)   # 32 → 8
self.value = nn.Linear(n_embd, head_size, bias=False)   # 32 → 8
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
self.dropout = nn.Dropout(dropout)
```

- Three **learnable** matrices, each 32×8. They are the head's only parameters (3 × 256 = 768).
  `nn.Linear` applies the **same** matrix to every token independently.
- `tril` is an 8×8 lower-triangular matrix of ones: the causal mask. `register_buffer` means it's saved
  with the model and moved to the GPU along with it, but **not learned**.
- `dropout`: random zeroing of attention weights during training (0.0 for now).

### 3.3 The computation (`forward`, lines 15–25), step by step with real numbers

To keep the numbers readable, here's **one sequence** of 3 tokens, `"c" "a" "t"`, with `n_embd=4` and
`head_size=2`. I chose the weights by hand; in the real model they're learned.

```
x (T=3, C=4):           Wq (4×2)     Wk (4×2)     Wv (4×2)
  c  [1, 0, 1, 0]       [1, 0]       [0, 1]       [1, 0]
  a  [0, 1, 0, 1]       [0, 1]       [1, 0]       [0, 2]
  t  [1, 1, 0, 0]       [1, 0]       [1, 1]       [0, 0]
                        [0, 1]       [0, 0]       [1, 1]
```

#### Lines 17–18: compute keys and queries
```python
k = self.key(x)      # (B,T,hs)
q = self.query(x)    # (B,T,hs)
```
```
q = x @ Wq:          k = x @ Wk:
  c [2, 0]             c [1, 2]
  a [0, 2]             a [1, 0]
  t [1, 1]             t [1, 1]
```
Each token now has a 2-number "question" (q) and a 2-number "label" (k).

#### Line 19: scores, every query against every key
```python
wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5     # (B,T,hs) @ (B,hs,T) → (B,T,T)
```
`k.transpose(-2,-1)` swaps the last two dimensions so the matrix multiply pairs every query with every
key. Entry `[t, s]` is the dot product `q_t · k_s`: **how much token t is interested in token s**.

```
q @ kᵀ:                 keys →   c    a    t
              queries   c      [ 2,   2,   2 ]
                 ↓      a      [ 4,   0,   2 ]      ← 'a' strongly matches 'c' (4)
                        t      [ 3,   1,   2 ]
```
Then multiply by `1/√head_size = 1/√2`:
```
scaled:                 [ 1.41, 1.41, 1.41 ]
                        [ 2.83, 0.00, 1.41 ]
                        [ 2.12, 0.71, 1.41 ]
```

**Why scale?** A dot product sums `head_size` products, so its size grows with `head_size` (variance
≈ head_size for random vectors). Large scores make softmax nearly one-hot. Each token would then attend
to just one other token, and the gradients would almost vanish. Dividing by √head_size keeps the
scores around variance 1.

#### Line 20: mask the future
```python
wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
```
`tril[:T,:T]` is the top-left T×T corner of the mask, because T can be shorter than `block_size`
during generation. Wherever the mask is 0 (above the diagonal = the future), the score becomes −∞:
```
masked:                 [ 1.41,  -inf,  -inf ]     'c' may see: c
                        [ 2.83,  0.00,  -inf ]     'a' may see: c, a
                        [ 2.12,  0.71,  1.41 ]     't' may see: c, a, t
```

#### Line 21: softmax, turning scores into weights
```python
wei = F.softmax(wei, dim=-1)
```
Each **row** becomes positive numbers summing to 1. Since e^(−∞) = 0, the future gets exactly 0.
```
weights:                [ 1.00, 0.00, 0.00 ]
                        [ 0.94, 0.06, 0.00 ]       'a' puts 94% of its attention on 'c'
                        [ 0.58, 0.14, 0.28 ]       't' spreads it: 58% c, 14% a, 28% itself
```
This T×T matrix is **the attention pattern**: row *t* says how token *t* splits its attention over
tokens 0..t. In Step 4 these rows were equal averages (`[0.33, 0.33, 0.33]`). Now they depend on the
content of the tokens.

#### Line 22: dropout (training only, 0.0 for now)
It randomly zeroes some attention weights, which keeps the model from relying on a single connection.

#### Lines 23–24: values and the weighted sum
```python
v = self.value(x)    # (B,T,hs)
out = wei @ v        # (B,T,T) @ (B,T,hs) → (B,T,hs)
```
```
v = x @ Wv:      c [1, 0]    a [1, 3]    t [1, 2]

out row for 't' = 0.58·[1,0] + 0.14·[1,3] + 0.28·[1,2] = [1.00, 0.99]

out:   c [1.00, 0.00]     ← only its own value
       a [1.00, 0.17]     ← mostly c's value, a little of its own
       t [1.00, 0.99]     ← a mix of all three
```
**Each token's output is a weighted average of the values of the tokens it attended to.** That's how
information moves between positions: `'t'`'s new vector now contains information from `'c'` and `'a'`.

#### Line 25: return
`out` has shape (B,T,head_size): one updated vector per token.

### 3.4 Why keys and values are separate

The **key** decides *whether* a token gets attention. The **value** decides *what it passes on*. A
token can advertise one thing ("I'm a vowel") and pass on another ("here's what sound I make"). Using
one vector for both would force those to be the same.

### 3.5 The whole head in one formula

$$\text{out} = \text{softmax}\!\left(\frac{(xW_q)(xW_k)^\top}{\sqrt{d_k}} + \text{mask}\right)(xW_v)$$

Lines 17–24 compute exactly this, batched over B sequences.

---

## 4. Stage 3: many heads in parallel (`MultiHeadAttention`, lines 27–44)

One head computes **one** attention pattern. But predicting a character benefits from several
relationships at once: the previous character, the vowels in the word, whether we're right after a
newline. So several heads run side by side, each with its own Wq, Wk, Wv.

### 4.1 Building the layers (lines 30–38)
```python
head_size = n_embd // n_head                              # 32 // 4 = 8
self.heads = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)])
self.proj = nn.Linear(n_embd, n_embd)                     # 32 → 32
self.dropout = nn.Dropout(dropout)
```
- **4 independent heads**, each mapping 32 → 8. They start with different random weights and get
  different gradients, so they **specialize** in different patterns.
- **`nn.ModuleList`** registers the heads as part of the model. With a plain Python list,
  `model.parameters()` would miss them, the optimizer would never train them, and `.to(device)` wouldn't
  move them.
- **`proj`**: a fully connected 32→32 layer (1,056 params) that **mixes** what the heads found.
- `n_embd % n_head == 0` is required so that 4 heads × 8 = 32 exactly: the output must match the
  input width.

### 4.2 The computation (lines 40–44)
```python
out = torch.cat([h(x) for h in self.heads], dim=-1)   # 4 × (B,T,8) → (B,T,32)
out = self.dropout(self.proj(out))                     # (B,T,32)
```
```
x (B,T,32) ─┬─▶ head 1 → (B,T,8)  e.g. "attend to the previous char"
            ├─▶ head 2 → (B,T,8)  e.g. "attend to the last vowel"
            ├─▶ head 3 → (B,T,8)  e.g. "attend to the start of the line"
            └─▶ head 4 → (B,T,8)  ...
                    │ concat on the last dim
                    ▼
     per token: [ h1(8) | h2(8) | h3(8) | h4(8) ] = 32 numbers
                    │ proj: each output number sees all 32 → combines the heads
                    ▼
              (B,T,32)
```
Every head receives the **same** `x`. They differ only in their weights. (The patterns listed are
examples of what heads *can* learn. You'll see what yours actually learn in Step 11.)

---

## 5. Stage 4: from vectors to predictions (lines 88, 94–98)

```python
logits = self.lm_head(x)        # Linear 32 → 65: (B,T,32) → (B,T,65)
loss = F.cross_entropy(logits.view(B*T, -1), targets.view(B*T))
```
- `lm_head` turns each token's 32-number vector (which now holds information about its past) into
  **65 scores** for the next character.
- Cross-entropy compares all B×T = 256 predictions with their targets and averages them into one loss.

Unlike the bigram, position *t*'s scores now depend on **tokens 0..t**, not just token *t*.

---

## 6. How training shapes attention

There's no special "attention training". It's the same loop as the bigram:

```
forward:   idx → embeddings → heads (q,k,v → scores → mask → softmax → weighted sum) → proj → lm_head → loss
backward:  loss.backward() sends gradients back through EVERY step above
update:    optimizer.step() adjusts every parameter
```

The gradients reach **Wq and Wk** through the softmax weights. If attending more to some earlier token
would have lowered the loss, the gradient nudges Wq and Wk so that query and key match better next time.
The gradients reach **Wv** through the weighted sum, which improves *what* gets passed on. They also
reach `proj`, `lm_head`, and both embedding tables.

So the attention patterns are **learned**, as a side effect of minimizing next-character loss.

---

## 7. A full shape trace (B=32, T=8, n_embd=32, n_head=4)

| step | code | shape |
|---|---|---|
| input ids | `idx` | (32, 8) |
| token embeddings | `token_emb(idx)` | (32, 8, 32) |
| position embeddings | `pos_emb(arange(8))` | (8, 32) |
| sum | `x` | (32, 8, 32) |
| **per head:** keys, queries | `key(x)`, `query(x)` | (32, 8, 8) each |
| keys transposed | `k.transpose(-2,-1)` | (32, 8, 8) |
| scores | `q @ kᵀ * 8**-0.5` | (32, 8, **8**): T×T per sequence |
| masked + softmax | `wei` | (32, 8, 8), rows sum to 1 |
| values | `value(x)` | (32, 8, 8) |
| head output | `wei @ v` | (32, 8, 8) |
| **all heads:** concat | `torch.cat(..., -1)` | (32, 8, 32) |
| projection | `proj(...)` | (32, 8, 32) |
| logits | `lm_head(x)` | (32, 8, 65) |
| flattened | `logits.view(256, 65)` | (256, 65) |
| loss | `cross_entropy` | () a single number |

Two kinds of "8" appear here: **T = 8** (sequence length) and **head_size = 8** (32/4). They're
the same number only by chance. In the scores, `(32, 8, 8)` is **T × T**.

---

## 8. Training vs generation

| | training (`forward` with targets) | generation (`generate`) |
|---|---|---|
| input | a random (B,T) batch | the text so far, cropped to the last `block_size` tokens (line 103) |
| predictions used | **all** T positions, each with its own target | **only the last** position (`logits[:, -1, :]`) |
| mask's role | stops each position from seeing its own answer | does the same, so generation behaves the way training did |
| weights change? | yes | no (`@torch.no_grad()`) |

Why crop with `idx[:, -self.block_size:]`? `pos_emb` has only `block_size` rows, so position 8 or
higher would be an index error. It also matches what the model saw during training.

---

## 9. Parameter count (`MultiHeadLM`, n_embd=32, n_head=4)

| part | calculation | params |
|---|---|---|
| token_emb | 65 × 32 | 2,080 |
| pos_emb | 8 × 32 | 256 |
| 4 heads (q, k, v) | 4 × 3 × (32 × 8) | 3,072 |
| proj | 32 × 32 + 32 | 1,056 |
| lm_head | 32 × 65 + 65 | 2,145 |
| **total** | | **8,609** |

---

## 10. Common confusions

**"Does attention have a weight for each pair of tokens?"** No. The T×T `wei` matrix is **computed
fresh on every forward pass** from the current tokens. It's an activation, not a parameter. The only
learned weights are Wq, Wk and Wv. That's why the same head gives different attention patterns for
different text.

**"Why is it called *self*-attention?"** Queries, keys and values all come from the **same** sequence
`x`. (In cross-attention, used in translation models, the keys and values come from a different
sequence.)

**"Do the B sequences in a batch attend to each other?"** No. Every matrix multiply is batched along B,
so each sequence has its own T×T attention matrix. They're processed together only for speed.

**"What does the mask actually block?"** Information flow from later positions to earlier ones.
`test_model.py` checks this: changing token 5 leaves outputs 0–4 exactly the same.

**"Why softmax rather than just using the scores?"** Softmax makes each row a proper weighted average
(positive, summing to 1), and it gives exactly 0 to the −∞ entries. Without it the output would scale
unpredictably and the mask wouldn't work.

**"What's still missing?"** After attention gathers information, nothing *processes* it per token
(Step 7: the feed-forward layer), and there's only one layer (Step 8: stacked blocks with residual
connections and LayerNorm).

---

## 11. Check your understanding

Try answering these without looking back:

1. In the worked example, why is row 0 of the weights always `[1, 0, 0]`, whatever the scores are?
2. What would happen to the training loss, and to the generated text, if you removed line 20 (the mask)?
3. If `head_size` were 64 and you removed the `** -0.5` scaling, what would the attention weights look like at the start of training?
4. What shape is `wei` for B=32, T=8? Does that depend on `head_size`?
5. Why must `self.heads` be an `nn.ModuleList` and not a plain list?
6. If two heads started with identical weights, what would happen to them during training?
7. Which parameters receive gradients when the loss goes down because a head learned to attend to the previous vowel?

<details><summary>Answers</summary>

1. Token 0 can only see itself. The mask sets every other entry to −∞, and softmax of a single finite value is 1.
2. Every position could see the next token, which is its own target. The training loss would drop far too low, because the model copies the answer. During generation there's no future token to copy, so the output would be garbage.
3. The scores would have a variance of about 64, so softmax would be nearly one-hot: each token attends to one other token. Learning would be slow because the gradients through softmax almost vanish.
4. (32, 8, 8), which is B × T × T. It doesn't depend on `head_size`, which disappears in the dot product.
5. So PyTorch registers the heads' parameters. Otherwise `model.parameters()` misses them, the optimizer never trains them, and `.to(device)` doesn't move them.
6. They'd get identical gradients and stay identical forever, so you'd waste a head. Random initialization breaks this symmetry.
7. That head's Wq and Wk (they make the matching vowel score high), its Wv (what gets passed on), plus `proj`, `lm_head` and the embeddings, which all sit on the path from the input to the loss.
</details>
