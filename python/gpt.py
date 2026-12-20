import torch
import torch.nn as nn
import torch.nn.functional as F

# tokenizer
with open('data/input.txt', 'r', encoding = 'utf-8') as file:
    text = file.read()

chars = sorted(set(text))

char_to_id = {}
for i, char in enumerate(chars):
    char_to_id[char] = i

def encode(s: str):
    res = []
    for char in s:
        res.append(char_to_id[char])
    return res
# print(encode("hello"))

def decode(res: list):
    s = ""
    for i in res:
        s += chars[i]
    return s
# print(decode(encode("hello")))

# train test split
data = torch.tensor(encode(text))

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

device = "cuda"
batch_size = 32
block_size = 8
vocab_size = len(chars)


def get_batch(source):
    start = torch.randint(len(source) - block_size, (batch_size,))
    x = [] 
    y = []
    for i in start:
        x.append(source[i:i+block_size])
        y.append(source[i+1:i+block_size+1])
    x = torch.stack(x)
    y = torch.stack(y)
    return x.to(device), y.to(device)

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(32, 8, bias = False)
        self.key = nn.Linear(32, 8, bias = False)
        self.value = nn.Linear(32, 8, bias = False)

    def forward(self, x):
        T = x.shape[-2]
        looking = self.query(x)
        have = self.key(x)
        says = self.value(x)

        allowed = torch.tril(torch.ones(T, T, device = x.device))
        scores = looking @ have.transpose(-2, -1) / 8**0.5
        scores = scores.masked_fill(allowed == 0, float("-inf"))
        weights = torch.softmax(scores, dim = -1) 

        return weights @ says


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(32)
        self.norm2 = nn.LayerNorm(32)
        self.heads = nn.ModuleList([Head() for i in range(4)])
        self.think = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
        )
    
    def forward(self, x):
        results = []
        for head in self.heads:
            results.append(head(self.norm1(x)))
        x = x + torch.cat(results, dim = -1)
        x = x + self.think(self.norm2(x))
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(32)
        self.emb = nn.Embedding(vocab_size, 32)
        self.pos = nn.Embedding(block_size, 32)
        self.blocks = nn.Sequential(Block(), Block(), Block())
        self.out = nn.Linear(32, vocab_size)

    def forward(self, ids):
        T = ids.shape[-1]                           # letters per chunk, 8
        spots = torch.arange(T, device = ids.device)  # 0, 1, 2, ... 7
        x = self.emb(ids) + self.pos(spots)         # who it is + where it is
        x = self.blocks(x)
        return self.out(self.norm(x))

model = Model().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr = 0.003)

for step in range(3001):
    x, y = get_batch(train_data)
    scores = model(x)
    loss = F.cross_entropy(scores.view([batch_size*block_size,vocab_size]), y.view(batch_size*block_size))
    optimizer.zero_grad() #clear notes from last time
    loss.backward() # work out which way to nudge each number
    optimizer.step() # single step nudge
    if step % 300 == 0:
        print(step, loss.item())

total = 0
with torch.no_grad():
    for i in range(200):
        x, y = get_batch(val_data) # get a batch from val_data
        scores = model(x)    # scores, then loss, same as in training
        loss = F.cross_entropy(scores.view([batch_size*block_size, vocab_size]), y.view(batch_size*block_size))    # add loss.item() to total
        total += loss.item()
print("val loss:", total / 200)

output = [0]      # start with a line break

for i in range(500):
    recent = torch.tensor(output[-block_size:], device = device)   # up to the last 8 IDs
    scores = model(recent)                        # one row of 65 per letter
    scores = scores[-1]                              # keep only the last row
    odds = torch.softmax(scores, dim = -1)
    random_id = torch.multinomial(odds, 1).item()
    output.append(random_id)  # softmax, multinomial and append, same as your old loop

print(decode(output))