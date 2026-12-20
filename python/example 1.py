import torch
import torch.nn as nn

think = nn.Linear(4, 4)
x = torch.randn(3, 4)         # 3 letters, 4 features each

before = think(x)
x[0] = 100.                   # wreck only the first letter
after = think(x)

print((before - after).abs().sum(dim=-1))    # how much each letter changed