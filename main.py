import torch.nn as nn

from torch.utils.data import DataLoader

from data.dataset import CustomDataset

from models.mlp import MLP

from optimizers.sgd import SGD

from trainers.trainer import Trainer


# Dataset
dataset = CustomDataset()

dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

# Model
model = MLP()

# Custom Optimizer
optimizer = SGD(
    model.parameters(),
    lr=0.01
)

# Loss
criterion = nn.CrossEntropyLoss()

# Trainer
trainer = Trainer(
    model,
    optimizer,
    criterion
)

trainer.fit(
    dataloader,
    epochs=10
)