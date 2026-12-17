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
# print(len(train_data), len(val_data))

batch_size = 4
block_size = 8

def get_batch(source):
    start = torch.randint(len(source) - block_size, (batch_size,))
    x = [] 
    y = []
    for i in start:
        x.append(source[i:i+block_size])
        y.append(source[i+1:i+block_size+1])
    x = torch.stack(x)
    y = torch.stack(y)
    return x, y

# x, y = get_batch(train_data)
# print(x.shape, y.shape)

# x, y = get_batch(val_data)
# print(x.shape, y.shape)

vocab_size = len(chars)
table = nn.Embedding(vocab_size, vocab_size)
x, y = get_batch(train_data)
scores = table(x)

loss = F.cross_entropy(scores.view([batch_size*block_size,vocab_size]), y.view(batch_size*block_size))
print(loss)
