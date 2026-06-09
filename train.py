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

class model_simple(nn.Module):
    def __init__(self, input_size, output_size, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return torch.softmax(self.layer3(x), dim=1)

input_size = 32
output_size = 12
hidden_size = 64
learning_rate = 0.1

model = model_simple(input_size, output_size, hidden_size)

#print(model)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Dummy data
X = torch.randn(64, input_size)      # Batch of 64 samples
y = torch.randint(0, output_size, (64,))

# print(X.shape, y.shape)
# print(y)

# Training loop
num_epochs = 10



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



