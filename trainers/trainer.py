class Trainer:

    def __init__(
        self,
        model,
        optimizer,
        criterion,
        device="cpu"
    ):

        self.model = model.to(device)

        self.optimizer = optimizer

        self.criterion = criterion

        self.device = device

    def train_one_epoch(
        self,
        dataloader
    ):

        self.model.train()

        total_loss = 0

        for X, y in dataloader:

            X = X.to(self.device)
            y = y.to(self.device)

            outputs = self.model(X)

            loss = self.criterion(
                outputs,
                y
            )

            self.optimizer.zero_grad()

            loss.backward()

            self.optimizer.step()

            total_loss += loss.item()

        return (
            total_loss /
            len(dataloader)
        )

    def fit(
        self,
        dataloader,
        epochs
    ):

        for epoch in range(epochs):

            loss = self.train_one_epoch(
                dataloader
            )

            print(
                f"Epoch {epoch+1}: "
                f"{loss:.4f}"
            )