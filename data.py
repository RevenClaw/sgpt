import torch

with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()
chars = sorted(set(text))
vocab_size = len(chars)

stoi = {ch: i for i,ch in enumerate(chars)}
itos = {i: ch for i,ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train = data[:n]
val = data[n:]

device = "cuda" if torch.cuda.is_available() else "cpu"

def get_batch(split, batch_size, block_size):
    d = train if split == "train" else val
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

if __name__ == "__main__":
    print("vocab size:", vocab_size)
    print("vocab:", repr("".join(chars)))
    print("data:", data.shape, data.dtype)
    print("first 20 ids:", data[:20].tolist())
    print("encode:", encode("hii there"))
    print("decode:", decode(encode("hii there")))
    assert decode(encode("hello there")) == "hello there"
    print("train/val:", len(train), len(val))
    torch.manual_seed(1337)
    xb, yb = get_batch("train", batch_size=4, block_size=8)
    print("device:", xb.device)
    print("x:", xb.shape, "\n", xb)
    print("y:", yb.shape, "\n", yb)

    print("\nThe 8 examples hidden in row 0:")
    for t in range(8):
        context = xb[0, : t + 1].tolist()
        target = yb[0, t].item()
        print(f"  {decode(context)!r:12} -> {decode([target])!r}")