import torch

looking = torch.tensor([[1., 0.],     # F
                        [0., 1.],     # i
                        [1., 2.]])    # r

have = torch.tensor([[1., -1.],       # F
                     [2., 1.],        # i
                     [0., 1.]])       # r

says = torch.tensor([[1., 4.],     # F
                     [3., 0.],     # i
                     [5., 2.]])    # r

allowed = torch.tril(torch.ones(3,3))
scores = looking @ have.T
scores = scores.masked_fill(allowed == 0, float("-inf"))
weights = torch.softmax(scores, dim = 1)
print(weights @ says)
