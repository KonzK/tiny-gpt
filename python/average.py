import torch

rows = torch.tensor([[1., 4.],  # F   
                    [3., 0.],  # i
                    [5., 2.]])  # r

res = []

for i in range(1, len(rows)+1):
    res.append(rows[:i].mean(dim=0))

no = float("-inf")
scores = torch.tensor([[0., no, no],
                       [0., 0., no],
                       [0., 0., 3.]])
weights = torch.softmax(scores, dim=1)
print(weights)
