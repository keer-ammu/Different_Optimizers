import torch
from torch.utils.data import Dataset

class CustomDataset(Dataset):

    def __init__(self, num_samples=1000):

        self.X = torch.randn(num_samples, 10)

        self.y = (
            self.X[:, 0] +
            self.X[:, 1]
            > 0
        ).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]