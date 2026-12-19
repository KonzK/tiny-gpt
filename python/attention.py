import torch
import torch.nn as nn

emb = nn.Embedding(65, 32)
x = emb(torch.tensor([18, 47, 56]))     # F, i, r

query = nn.Linear(32, 16, bias=False)
key   = nn.Linear(32, 16, bias=False)
value = nn.Linear(32, 16, bias=False)

looking = query(x)
have = key(x)
says = value(x)

allowed = torch.tril(torch.ones(3,3))
scores = looking @ have.T / 16**0.5
scores = scores.masked_fill(allowed == 0, float("-inf"))
weights = torch.softmax(scores, dim = 1)
print("weights : ", weights, "; shape of weights : ", weights.shape)
print(weights @ says)
