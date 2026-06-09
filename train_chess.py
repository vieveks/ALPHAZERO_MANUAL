'''
what do i want to build here? 

first the value model n

first lets build a linear neural network that takes in a chess position as an input array and then predicts moves"
'''

import torch
from torch import nn
from torch import optim

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# torch.cuda.set_device(device)

# now lets get the actual chess data working here with getting to read a pgn game and training the model on it

import json

import chess
import torch

import chess

NUM_ACTIONS = 4096

def move_to_index(move):

    return (
        move.from_square * 64
        + move.to_square
    )


def index_to_move(index):

    from_square = index // 64
    to_square = index % 64

    return chess.Move(
        from_square,
        to_square
    )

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

    tensor = torch.zeros((12, 8, 8), dtype=torch.float32)

    for square, piece in board.piece_map().items():

        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        channel = PIECE_TO_CHANNEL[piece.symbol()]

        tensor[channel, row, col] = 1.0

    return tensor

def load_chess_data(path="chess_dataset.jsonl"):
    dataset = []

    with open(path, "r") as f:
        for line in f:
            dataset.append(json.loads(line))

    return dataset

dataset = load_chess_data()
    
# input("Loaded chess data first line is {}, press enter to continue...".format(dataset[0]))
# input("Now lets test the board to tensor function, press enter to continue...")

# tensor = board_to_tensor(dataset[0]["position"])
# input(f"Tensor shape: {tensor.shape}")

# action = move_to_index(chess.Move.from_uci(dataset[0]["move"]))
# input(f"Action index for move {dataset[0]['move']} is {action}, press enter to continue...")
# input("proceed")

class model_simple(nn.Module):
    def __init__(self, input_size, output_size, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)

input_size = 12 * 8 * 8
output_size = NUM_ACTIONS
hidden_size = 64
learning_rate = 0.01

model = model_simple(input_size, output_size, hidden_size)

#print(model)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# # Dummy data
# X = torch.randn(64, input_size)      # Batch of 64 samples
# y = torch.randint(0, output_size, (64,))

# real data loading only on one batch now of 64 examples
# print("Preparing training data...")
# print([data["position"] for data in dataset[:64]])
# input("Press enter to continue...")


X = torch.stack([board_to_tensor(data["position"]).flatten() for data in dataset[:64]])
y = torch.tensor([move_to_index(chess.Move.from_uci(data["move"])) for data in dataset[:64]])

# print(X.shape, y.shape)
# print(y)

# Training loop
num_epochs = 1000



for epoch in range(num_epochs):
    # Forward pass
    outputs = model(X)
    loss = criterion(outputs, y)
    #print(outputs.shape, loss.item())

    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    #print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item()}')


    if (epoch+1) % 2 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')



