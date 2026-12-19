import torch
import torch.nn as nn

emb = nn.Embedding(65, 4)
lin = nn.Linear(4, 2, bias=False)

r = emb(torch.tensor(56))
print(r)         # 4 numbers: r's row
print(lin(r))    # 2 numbers: converted