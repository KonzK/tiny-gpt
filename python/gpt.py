import torch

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

data = torch.tensor(encode(text))
# print(decode(data[:20].tolist()))
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]
print(len(train_data), len(val_data))