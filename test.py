import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

print(torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([transforms.ToTensor()])
trainset = torchvision.datasets.CIFAR10(root="~/data",train=True,download=True,transform=transform)
testset = torchvision.datasets.CIFAR10(root='~/data', train=False, download=True, transform=transform)

train_size = int(0.8 * len(trainset))
val_size = len(trainset) - train_size
train_data, val_data = torch.utils.data.random_split(trainset, [train_size, val_size])

def loaders(b_size):
    #changed num_workers as running the model on GPU
    trainloader = torch.utils.data.DataLoader(train_data, batch_size=b_size, shuffle=True, num_workers=4, pin_memory=True)
    valloader = torch.utils.data.DataLoader(val_data, batch_size=b_size, shuffle=False, num_workers=4, pin_memory=True)
    testloader = torch.utils.data.DataLoader(testset, batch_size=b_size, shuffle=False, num_workers=4, pin_memory=True)
    return trainloader, valloader, testloader

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

def train_model(lr, batch_size, epochs):
    trainloader, valloader, testloader = loaders(batch_size)
    model = CNN().to(device)        #I am running the model on GPU
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(trainloader)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, labels in valloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        val_loss /= len(valloader)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")

    #Evaluation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"\nFinal Test Accuracy: {accuracy:.2f}%")

    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.legend()
    plt.title(f"LR={lr}, Batch={batch_size}")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.savefig(f"loss_lr{lr}_bs{batch_size}.png", dpi=300)
    plt.close()

    return accuracy

#hyperparameters
learning_rates = [0.1, 0.01, 0.001]
batch_sizes = [16, 32, 64]

results = {}

for lr in learning_rates:
    for bs in batch_sizes:
        print(f"\nRunning: LR={lr}, Batch Size={bs}")
        acc = train_model(lr, bs, epochs=10)
        results[(lr, bs)] = acc

print("\nFinal Results:")
for k, v in results.items():
    print(f"LR={k[0]}, Batch={k[1]} → Accuracy={v:.2f}%")
