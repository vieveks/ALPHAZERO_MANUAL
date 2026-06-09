import json
import chess
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader

# ==================================================
# Move Encoding
# ==================================================

NUM_ACTIONS = 4096

def move_to_index(move):
    return move.from_square * 64 + move.to_square


def index_to_move(index):
    from_square = index // 64
    to_square = index % 64

    return chess.Move(
        from_square,
        to_square
    )

# ==================================================
# Board Encoding
# ==================================================

PIECE_TO_CHANNEL = {
    'P': 0,
    'N': 1,
    'B': 2,
    'R': 3,
    'Q': 4,
    'K': 5,
    'p': 6,
    'n': 7,
    'b': 8,
    'r': 9,
    'q': 10,
    'k': 11,
}

def board_to_tensor(fen):

    board = chess.Board(fen)

    tensor = torch.zeros(
        (12, 8, 8),
        dtype=torch.float32
    )

    for square, piece in board.piece_map().items():

        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        channel = PIECE_TO_CHANNEL[
            piece.symbol()
        ]

        tensor[channel, row, col] = 1.0

    return tensor

# ==================================================
# Data Loading
# ==================================================

def load_chess_data(path="chess_dataset.jsonl"):

    dataset = []

    with open(path, "r") as f:

        for line in f:
            dataset.append(
                json.loads(line)
            )

    return dataset

# ==================================================
# Dataset Class
# ==================================================

class ChessDataset(Dataset):

    def __init__(self, data):

        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        x = board_to_tensor(
            sample["position"]
        ).flatten()

        y = move_to_index(
            chess.Move.from_uci(
                sample["move"]
            )
        )

        return x, y

# ==================================================
# Neural Network
# ==================================================

class ChessPolicyNet(nn.Module):

    def __init__(
        self,
        input_size=768,
        hidden_size=512,
        output_size=4096
    ):

        super().__init__()

        self.layer1 = nn.Linear(
            input_size,
            hidden_size
        )

        self.layer2 = nn.Linear(
            hidden_size,
            hidden_size
        )

        self.layer3 = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):

        x = torch.relu(
            self.layer1(x)
        )

        x = torch.relu(
            self.layer2(x)
        )

        logits = self.layer3(x)

        return logits

# ==================================================
# Main
# ==================================================

if __name__ == "__main__":

    # ------------------------------
    # Load Data
    # ------------------------------

    raw_data = load_chess_data()

    print(
        f"Loaded {len(raw_data)} positions"
    )

    dataset = ChessDataset(raw_data)

    dataloader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True
    )

    # ------------------------------
    # Model
    # ------------------------------

    model = ChessPolicyNet()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    # ------------------------------
    # Train
    # ------------------------------

    num_epochs = 20

    for epoch in range(num_epochs):

        total_loss = 0

        for X_batch, y_batch in dataloader:

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        avg_loss = (
            total_loss
            / len(dataloader)
        )

        print(
            f"Epoch {epoch+1}/{num_epochs} "
            f"Loss: {avg_loss:.4f}"
        )

    # ------------------------------
    # Quick Test
    # ------------------------------

    sample = raw_data[0]

    x = board_to_tensor(
        sample["position"]
    ).flatten()

    x = x.unsqueeze(0)

    with torch.no_grad():

        logits = model(x)

        pred_action = logits.argmax(
            dim=1
        ).item()

    pred_move = index_to_move(
        pred_action
    )

    print()
    print("Actual move   :", sample["move"])
    print("Predicted move:", pred_move.uci())