import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import matplotlib.pyplot as plt

#--------------------------------------------------------------------------------------------------------Preprocessing---------------------------------------------------------------------------------------------------------------------------------------
path = "data/airfoil_self_noise.dat"
raw = pd.read_csv(path, sep=r"\s+", skiprows = 0, header = None)
df = raw.sample(frac=1, random_state = 42)
df = df.reset_index(drop = True)
xtrain = df.iloc[:1201, :-1].values
ytrain = df.iloc[:1201, -1].values
xvalidate = df.iloc[1201:1352, :-1].values
yvalidate = df.iloc[1201:1352, -1].values
xtest = df.iloc[1352:, :-1].values
ytest = df.iloc[1352:, -1].values
ytrain = np.expand_dims(ytrain, axis = 1)
yvalidate = np.expand_dims(yvalidate, axis = 1)
ytest = np.expand_dims(ytest, axis = 1)

#Z-score Normalization:
mean = xtrain.mean(axis = 0, keepdims = True)
std = xtrain.std(axis = 0, keepdims = True)
xtrain = (xtrain-mean)/std
xvalidate = (xvalidate-mean)/std
xtest = (xtest-mean)/std

# Data preprocessing: Turn numpy arrays into Pytorch Tensors:
xtrain = torch.tensor(xtrain, dtype = torch.float32)
xvalidate = torch.tensor(xvalidate, dtype = torch.float32)
xtest = torch.tensor(xtest, dtype = torch.float32)
ytrain = torch.tensor(ytrain, dtype = torch.float32)
yvalidate = torch.tensor(yvalidate, dtype = torch.float32)
ytest = torch.tensor(ytest, dtype = torch.float32)


# Build DataLoaders:
traindata = TensorDataset(xtrain, ytrain)
validationdata = TensorDataset(xvalidate, yvalidate)
testdata = TensorDataset(xtest, ytest)

trainloader = DataLoader(traindata, batch_size = 64, shuffle = True)
validationloader = DataLoader(validationdata, batch_size = 151, shuffle = True)
testloader = DataLoader(testdata, batch_size = 151, shuffle = True)
#---------------------------------------------------------------------------------------------Neural Network Construction and Training---------------------------------------------------------------------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Available device: {device}")


#Define a Neural Network, Loss function and SGD optimizer:

class NeuralNetwork(nn.Module):
    def __init__(self):
         super().__init__()
         self.layer1 = nn.Linear(5,32)
         self.layer2 = nn.Linear(32, 128)
         self.drop1 = nn.Dropout(p=0.2)
         self.layer3 = nn.Linear(128, 32)
         self.drop2 = nn.Dropout(p=0.1)
         self.layer4 = nn.Linear(32, 1)
    def forward(self, x):
         x = torch.relu(self.layer1(x))
         x = torch.relu(self.layer2(x))
         x = self.drop1(x)
         x = torch.relu(self.layer3(x))
         x = self.drop2(x)
         x = self.layer4(x)
         return x
model = NeuralNetwork().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr = 0.003)

#Model training:

max_epoch = 10000
patience = 500
count = 0
train_track = []
validate_track = []
for epoch in range(max_epoch):
     model.train()
     for x_train, y_train in trainloader:
          x_train = x_train.to(device)
          y_train = y_train.to(device)
          optimizer.zero_grad()
          output = model(x_train)
          loss = criterion(output, y_train)
          loss.backward()
          optimizer.step()
     train_track.append(loss.item())

     #Validate model:
     model.eval()
     with torch.no_grad():
       for x_validate, y_validate in validationloader:
            x_validate = x_validate.to(device)
            y_validate = y_validate.to(device)
            output_validate = model(x_validate)
            loss_validate = criterion(output_validate, y_validate)
     validate_track.append(loss_validate.item())
     print(f"Epoch: {epoch+1}/{max_epoch}, Loss_train: {loss.item():.6f}, Loss_validate: {loss_validate.item():.6f}")

     #Early stopping:
     
     if(epoch>=1):
       if(loss_validate.item() > loss_min + 0.3):
           count +=1
           if(count > patience):
               break
       elif(loss_validate.item() < loss_min - 0.01):
           count = 0
           loss_min = loss_validate.item()
           torch.save(model.state_dict(), "model_state.pth")
     else:
         loss_min = loss_validate.item()

print("")

if(len(train_track) < max_epoch):
    print("Training forced stopped! Early stopped after ", len(train_track),"/", max_epoch, " epochs")
else:
    print("Training completed! Finished after " , len(train_track), " epochs")

print("")

print("Testing on Test Dataset:")
     

model.load_state_dict(torch.load("model_state.pth", weights_only=True))

#--------------------------------------------------------------------------------------------------Model Testing---------------------------------------------------------------------------------------------------------------------------------------

#Model testing:
criterion_MAE = nn.L1Loss()
model.eval()
with torch.no_grad():
    for x_test, y_test in testloader:
        x_test = x_test.to(device)
        y_test = y_test.to(device)
        output_test = model(x_test)
        loss_test_MSE = criterion(output_test, y_test)
        loss_test_MAE = criterion_MAE(output_test, y_test)

print("MSE on test data: ", loss_test_MSE.item())
print("MAE on test data: ", loss_test_MAE.item())
print("")
print("Training and Testing conducted on: ", device)
print("Showing Loss Tracking From Training Process:")
print("")

#Plot out the tracking of Loss:

epochs = range(1, len(train_track) + 1)
plt.plot(epochs, train_track, label="Learning curve (Train Loss)")
plt.plot(epochs, validate_track, label="Validation curve (Validate Loss)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
