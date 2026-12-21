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

if __name__ == "__main__":
    print("vocab size:", vocab_size)
    print("vocab:", repr("".join(chars)))
    print("data:", data.shape, data.dtype)
    print("first 20 ids:", data[:20].tolist())
    print("encode:", encode("hii there"))
    print("decode:", decode(encode("hii there")))
    assert decode(encode("hello there")) == "hello there"
    print("train/val:", len(train), len(val))