import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import numpy as np
from numpy import average
from matplotlib import pyplot as plt
import seaborn as sns
import pandas as pd

import datetime
import time

import torch 
import torch.nn as nn
import torch.nn.functional as F

import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

torch.manual_seed(74)
np.random.seed(74)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Define class names - MNIST Fashion dataset classes
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


# ===================== DATA LOADER =====================

def data_loader_FashionMNIST_custom_augmentation(batch_size=64, augmentation_type='none'):
    
    # Define different augmentation strategies
    augmentation_configs = {
        'none': transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Flip

        'minimal': transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Flip + crop + rotation

        'moderate': transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Flip + crop + rotation ( but more )

        'aggressive': transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(30),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Rot 

        'rotation_focused': transforms.Compose([
            transforms.RandomRotation(20),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Crop + Flip

        'crop_focused': transforms.Compose([
            transforms.RandomCrop(28, padding=6),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Crop + Flip + Rot + Trans

        'elastic': transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
    }
    
    # Get the selected augmentation transform
    train_transform = augmentation_configs.get(augmentation_type, augmentation_configs['moderate'])
    
    # Standard transform for validation and test
    standard_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # Load training data
    full_train_dataset = datasets.FashionMNIST('./data', train=True, download=True, transform=None)
    test_dataset = datasets.FashionMNIST('./data', train=False, transform=standard_transform)
    
    # Split into training and validation indices
    train_size = 50000
    val_size = 10000
    train_indices, val_indices = torch.utils.data.random_split(
        range(len(full_train_dataset)), [train_size, val_size]
    )
    
    # Create subsets with appropriate transforms
    train_dataset = torch.utils.data.Subset(
        datasets.FashionMNIST('./data', train=True, transform=train_transform),
        train_indices.indices
    )
    val_dataset = torch.utils.data.Subset(
        datasets.FashionMNIST('./data', train=True, transform=standard_transform),
        val_indices.indices
    )
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(train_dataset, 
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=4, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, 
                                             batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, 
                                              batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, val_loader, full_train_dataset, train_dataset, test_dataset, val_dataset

def data_loader_FashionMNIST_final_training(batch_size=64, augmentation_type='moderate'):
    """
    Load data for FINAL training - uses entire 60,000 training samples
    No validation split - only train and test sets
    
    Args:
        batch_size: Batch size for data loaders
        augmentation_type: Type of augmentation ('none', 'minimal', 'moderate', etc.)
    """
    
    # Define augmentation strategies (same as before)
    augmentation_configs = {
        'none': transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Flip

        'minimal': transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Flip + crop + rotation

        'moderate': transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Flip + crop + rotation ( but more )

        'aggressive': transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(30),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Rot 

        'rotation_focused': transforms.Compose([
            transforms.RandomRotation(20),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Crop + Flip

        'crop_focused': transforms.Compose([
            transforms.RandomCrop(28, padding=6),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
        
        # Crop + Flip + Rot + Trans

        'elastic': transforms.Compose([
            transforms.RandomCrop(28, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ]),
    }
    
    # Get the selected augmentation transform
    train_transform = augmentation_configs.get(augmentation_type, augmentation_configs['moderate'])
    
    # Standard transform for test set
    standard_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # Load FULL training dataset (all 60,000 samples) and test dataset
    train_dataset = datasets.FashionMNIST('./data', train=True, download=True, 
                                          transform=train_transform)
    test_dataset = datasets.FashionMNIST('./data', train=False, 
                                         transform=standard_transform)
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(train_dataset, 
                                               batch_size=batch_size, 
                                               shuffle=True,
                                               num_workers=4, 
                                               pin_memory=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, 
                                              batch_size=batch_size, 
                                              shuffle=False)
    
    return train_loader, test_loader, train_dataset, test_dataset


# ===================== DATA DISPLAY FUNCTIONS =====================

def data():

    train_loader, test_loader, val_loader, full_train_dataset, train_dataset, test_dataset, val_dataset = data_loader_FashionMNIST()

    print(f"full_train_dataset size: {len(full_train_dataset)}")
    print(f"labels: {full_train_dataset.classes}")
    print(f"How many labels: {len(full_train_dataset.classes)}")
    print(f"train_dataset size: {len(train_dataset)}")
    print(f"val_dataset size: {len(val_dataset)}")
    print(f"test_dataset size: {len(test_dataset)}")

    # We will analyze one batch from the training dataset
    batch_img, batch_labels = next(iter(train_loader))
    #iter(train_loader) converts the DataLoader into an iterator
    #next() gets the next item from the iterator- in our case the first batch

    print(f"Batch shape: {batch_img.shape}")
    print(f"Min value: {batch_img.min():.4f}, Max value: {batch_img.max():.4f}")
    print(f"Mean: {batch_img.mean():.4f}, Std: {batch_img.std():.4f}")

def showdata():

    train_loader, test_loader, val_loader, full_train_dataset, train_dataset, test_dataset, val_dataset = data_loader_FashionMNIST()

    def imshow(img):
        img = img / 2 + 0.5     # unnormalize
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    # get some random training images
    dataiter = iter(train_loader)
    images, labels = next(dataiter)

    print(images.shape)
    print(labels.shape)

    BATCH_SIZE = 64

    # show images
    imshow(torchvision.utils.make_grid(images))
    # print labels
    print(' '.join(f'{class_names[labels[j]]:5s}' for j in range(BATCH_SIZE)))

def showdata_augmented():

    train_loader, test_loader, val_loader, full_train_dataset, train_dataset, test_dataset, val_dataset = data_loader_FashionMNIST_augmented()

    def imshow(img):
        img = img / 2 + 0.5     # unnormalize
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    # get some random training images
    dataiter = iter(train_loader)
    images, labels = next(dataiter)

    print(images.shape)
    print(labels.shape)

    BATCH_SIZE = 64

    # show images
    imshow(torchvision.utils.make_grid(images))
    # print labels
    print(' '.join(f'{class_names[labels[j]]:5s}' for j in range(BATCH_SIZE)))

# ===================== MODEL DEFINITIONS =====================

class ConvNet1(nn.Module): #shallow and narrow
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=(3, 3), padding=1) 
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=2)                     
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), padding=1)
                                                                                
        self.fc1 = nn.Linear(in_features=32 * 7 * 7, out_features=128) # 
        self.fc2 = nn.Linear(in_features=128, out_features=10)
    

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) #28(input) - 3(kernel size) + 2*1(padding) +1=28 (output size) -> 14 (after pooling), parameters: (1*3*3+1)*8= 80
        x = self.pool(F.relu(self.conv2(x))) #14(input)-3(kernel size) + 2*1(padding) +1=14 (output size), 7 x 7 after Pool2, paratmeters: (8*3*3+1)*16=1168

        x = torch.flatten(x, 1) # flatten all dimensions except batch : 16*7*7= 784 Features
        x = F.relu(self.fc1(x)) #(784 + 1) *256 = 200960 parameters
        x = self.fc2(x) # (128 +1) * 10 = 1290parameters
        return x

class ConvNet2(nn.Module): #shallow and wide
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(3, 3), padding=1) 
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=2)                     
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), padding=1)
                                                                                
        self.fc1 = nn.Linear(in_features=64 * 7 * 7, out_features=256) # 
        self.fc2 = nn.Linear(in_features=256, out_features=10)
    

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) #28(input) - 3(kernel size) + 2*1(padding) +1=28 (output size) -> 14 (after pooling), parameters: (1*3*3+1)*8= 80
        x = self.pool(F.relu(self.conv2(x))) #14(input)-3(kernel size) + 2*1(padding) +1=14 (output size), 7 x 7 after Pool2, paratmeters: (8*3*3+1)*16=1168

        x = torch.flatten(x, 1) # flatten all dimensions except batch : 16*7*7= 784 Features
        x = F.relu(self.fc1(x)) #(784 + 1) *256 = 200960 parameters
        x = self.fc2(x) # (128 +1) * 10 = 1290parameters
        return x

class ConvNet3(nn.Module): # medium depth
     
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=(3, 3), padding=1) 
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=2)                     
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), padding=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), padding=1)
                                                                                
        self.fc1 = nn.Linear(in_features=64 * 3 * 3, out_features=128) # 
        self.fc2 = nn.Linear(in_features=128, out_features=10)
    

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) #28(input) - 3(kernel size) + 2*1(padding) +1=28 (output size) -> 14 (after pooling), parameters: (1*3*3+1)*8= 80
        x = self.pool(F.relu(self.conv2(x))) #14(input)-3(kernel size) + 2*1(padding) +1=14 (output size), 7 x 7 after Pool2, paratmeters: (8*3*3+1)*16=1168
        x = self.pool(F.relu(self.conv3(x)))

        x = torch.flatten(x, 1) # flatten all dimensions except batch : 16*7*7= 784 Features
        x = F.relu(self.fc1(x)) #(784 + 1) *256 = 200960 parameters
        x = self.fc2(x) # (128 +1) * 10 = 1290parameters
        return x

class ConvNet4(nn.Module): # Deep & Narrow
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=(3, 3), padding=1) 
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=2)                     
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), padding=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3, 3), padding=1)
        self.conv4 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), padding=1)

        self.fc1 = nn.Linear(in_features=64 * 1 * 1, out_features=128) # 
        self.fc2 = nn.Linear(in_features=128, out_features=10)
    

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) #28(input) - 3(kernel size) + 2*1(padding) +1=28 (output size) -> 14 (after pooling), parameters: (1*3*3+1)*8= 80
        x = self.pool(F.relu(self.conv2(x))) #14(input)-3(kernel size) + 2*1(padding) +1=14 (output size), 7 x 7 after Pool2, paratmeters: (8*3*3+1)*16=1168
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))


        x = torch.flatten(x, 1) # flatten all dimensions except batch : 16*7*7= 784 Features
        x = F.relu(self.fc1(x)) #(784 + 1) *256 = 200960 parameters
        x = self.fc2(x) # (128 +1) * 10 = 1290parameters
        return x

class ConvNet5(nn.Module): # Deep & Wide
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(3, 3), padding=1) 
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=2)                     
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 3), padding=1)

        self.fc1 = nn.Linear(in_features=128 * 3 * 3, out_features=256) # 
        self.fc2 = nn.Linear(in_features=256, out_features=10)
    

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) #28(input) - 3(kernel size) + 2*1(padding) +1=28 (output size) -> 14 (after pooling), parameters: (1*3*3+1)*8= 80
        x = self.pool(F.relu(self.conv2(x))) #14(input)-3(kernel size) + 2*1(padding) +1=14 (output size), 7 x 7 after Pool2, paratmeters: (8*3*3+1)*16=1168
        x = self.pool(F.relu(self.conv3(x)))


        x = torch.flatten(x, 1) # flatten all dimensions except batch : 16*7*7= 784 Features
        x = F.relu(self.fc1(x)) #(784 + 1) *256 = 200960 parameters
        x = self.fc2(x) # (128 +1) * 10 = 1290parameters
        return x
    
class Best_ConvNet(nn.Module): # best convnet 

    def __init__(self, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(3, 3), padding=1) 
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=2)                     
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), padding=1)
        
        self.dropout = nn.Dropout(p=dropout_rate)
                                                                                
        self.fc1 = nn.Linear(in_features=64 * 7 * 7, out_features=256) # 
        self.fc2 = nn.Linear(in_features=256, out_features=10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))) #28(input) - 3 (kernel size) 2*1(padding) +1=28 (output size) -> 14 (after pooling)
        x = self.pool(F.relu(self.conv2(x))) #14 x 14 after Conv2, 7 x 7 after Pool2
        x = torch.flatten(x, 1) # flatten all dimensions except batch : 16*7*7= 784 Features
        x = self.dropout(x)
        x = F.relu(self.fc1(x)) #(784 + 1) *120 = 94260 parameters
        x = self.dropout(x)
        x = self.fc2(x) # (84 +1) * 10 = 850 parameters
        return x
    
# ===================== MODEL TRAINING FUNCTION =====================

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = np.inf

    def should_stop(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"Early stopping triggered. No improvement for {self.patience} epochs.")
                return True
        return False
    
def train_model_with_early_stopping(model, optimizer, train_loader, val_loader, device, num_epochs=50, patience=10, min_delta=0.001):

    loss_fn = nn.CrossEntropyLoss()

    epoch_train_losses = []
    epoch_val_losses = []
    epoch_val_accuracies = []
    
    best_validation_loss = np.inf
    best_epoch = 0
    
    early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)

    for epoch in range(num_epochs):
        print('-'*20, f'Epoch {epoch}', '-'*20)

        # Train one epoch
        model.train()
        epoch_train_loss = 0.0 # --> initialising counter for all batch losses in epoch 

        for data, target in train_loader:  # data =  batch of images -> shape [batch_size, 1, 28, 28], target = corresponding labels 
            data, target = data.to(device), target.to(device) #if devide = "cuda" : data is moved to GPU for faster computing

            optimizer.zero_grad() #start fresh: deletes old gradients from old batch 
            outputs = model(data) #model caluclates
            loss = loss_fn(outputs, target) #Softmax and negative log likelyhood
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item() #sums up batch losses to calculate mean 

        average_epoch_train_loss= epoch_train_loss / len(train_loader) #len of train_loader = number of batches per epoch 
        epoch_train_losses.append(average_epoch_train_loss)


        # Evaluate on validation set at the end of the epoch
        model.eval()
        val_loss = 0 #initialising
        correct = 0 #initialising

        with torch.no_grad(): #no gradient calculation--> we want to evaluate not train
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                val_loss += loss_fn(outputs, target).item() #validation loss summed up over all batches

                probs = F.softmax(outputs, dim=1) #logits into probabilities with sum of 1
                pred = torch.argmax(probs, dim=1)  # get the index of the max probability as the predicted output
                correct += (pred == target).sum().item() #counts correct predictions

        average_val_loss = val_loss / len(val_loader)
        val_correct = correct / len(val_loader.dataset)

        epoch_val_losses.append(average_val_loss)
        epoch_val_accuracies.append(val_correct)

        print(f"Train Epoch {epoch} | Train Loss {average_epoch_train_loss:.4f}, "
             f"Validation set: Average loss: {average_val_loss:.4f}, "
             f"Validation Accuracy: ({100. * val_correct:.1f}%)\n")
        
          #  best model and best epoch
          
          
        if average_val_loss < best_validation_loss:
            best_validation_loss = average_val_loss
            best_epoch = epoch
            print(f"New best validation loss: {best_validation_loss:.4f} at epoch {best_epoch}")

        # Early Stopping check
        if early_stopping.should_stop(average_val_loss):
            print(f"Stopping early at epoch {epoch+1}")
            break
            
  

    return epoch_train_losses, epoch_val_losses, epoch_val_accuracies, best_epoch, best_validation_loss

def train_one_model(
    model,
    model_name,
    l2_weight=0.0,
    dropout_rate=0.0,
    num_epochs=50,
    batch_size=64,
    learning_rate=0.001,
    patience=10,
    min_delta=0.001,
    augmentation_type = 'none'
):
    
    # Load data based on augmented flag
    train_loader, test_loader, val_loader, _, _, _, _ = data_loader_FashionMNIST_custom_augmentation(
        batch_size=batch_size, 
        augmentation_type=augmentation_type
    )
    
    # Move model to device
    model = model.to(device)
    
    # Create optimizer with L2 regularization (weight_decay)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=l2_weight)
    
    # Train the model
    train_losses, val_losses, val_accuracies, best_epoch, best_val_loss = train_model_with_early_stopping(
        model, optimizer, train_loader, val_loader, device,
        num_epochs=num_epochs, patience=patience, min_delta=min_delta
    )
    # i dont think this does soemthing

    print(f'\n{model_name} Results:')
    print(f'Best Epoch: {best_epoch}')
    print(f'Training Loss at Best Epoch: {train_losses[best_epoch]:.4f}')
    print(f'Best Validation Loss: {best_val_loss:.4f}')
    print(f'Total Epochs Trained: {len(train_losses)}')
    print(f'Validation Accuracy at Best Epoch: {100. * val_accuracies[best_epoch]:.2f}%')
    
    return {
        'model': model,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'best_train_loss': train_losses[best_epoch],
        'num_epochs_trained': len(train_losses),
        'val_accuracies' : val_accuracies,
        'best_val_accuracy': val_accuracies[best_epoch],
        'augmentation_type': augmentation_type,
    }

# ===================== MODEL TESTING FUNCTION =====================

def test_all_models(num_epochs=50, batch_size=64, learning_rate=0.001, patience=10, min_delta=0.001):
    """
    Test different model architectures to find the best one
    """
    
    # Define all models
    models = {
        'ConvNet1': ConvNet1(),
        'ConvNet2': ConvNet2(),
        'ConvNet3': ConvNet3(),
        'ConvNet4': ConvNet4(),
        'ConvNet5': ConvNet5()
    }
    
    results_dict = {}
    
    # Train and test each model
    for model_name, model in models.items():
        print('\n' + '='*60)
        print(f'Training {model_name}')
        print('='*60)
        
        # Train using the core function
        results = train_one_model(
            model=model,
            model_name=model_name,
            l2_weight=0.0,
            dropout_rate=0.0,
            num_epochs=num_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
            min_delta=min_delta,
            augmentation_type = 'none'
        )
        
        results_dict[model_name] = results
        
        # Plot individual model
        plot_model(model_name, results['train_losses'], results['val_losses'], results['best_epoch'])
     
    # Save summary results to CSV
    summary_data = []
    for model_name, results in results_dict.items():
        summary_data.append({
            'Model': model_name,
            'Best_Epoch': results['best_epoch'],
            'Train_Loss_at_Best_Epoch': results['best_train_loss'],
            'Best_Val_Loss': results['best_val_loss'],
            'Val_Accuracy_at_Best_Epoch': results['best_val_accuracy'],
            'Total_Epochs_Trained': results['num_epochs_trained']
    })
    
    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv('model_comparison_summary.csv', index=False)
    print(f'\n✓ Model comparison summary saved to "model_comparison_summary.csv"')
    
    # Print comparison summary
    print('\n' + '='*60)
    print('COMPARISON SUMMARY')
    print('='*60)
    print(f"{'Model':<15} {'Best Epoch':<12} {'Train Loss':<12} {'Best Val Loss':<15} {'Val Accuracy':<12}")
    print('-'*70)
    for model_name, results in results_dict.items():
        print(  f"{model_name:<15} {results['best_epoch']:<12} {results['best_train_loss']:<12.4f} "
                f"{results['best_val_loss']:<15.4f} {100.*results['best_val_accuracy']:<12.2f}%")
    
    return results_dict

def test_regularization_and_dropout(
    l2_weights=[0.0, 0.0001, 0.001, 0.01],
    dropout_rates=[0.0, 0.2, 0.3, 0.5],
    num_epochs=50,
    batch_size=64,
    learning_rate=0.001,
    patience=10,
    min_delta=0.001,
    augmentation_type = 'none'
):
   
    results_dict = {}
    all_results = []
    
    # Test each combination of L2 and dropout
    for l2_weight in l2_weights:
        for dropout_rate in dropout_rates:
            
            config_name = f"L2_{l2_weight}_Dropout_{dropout_rate}"
            
            print('\n' + '='*70)
            print(f'Testing: L2 Weight = {l2_weight}, Dropout Rate = {dropout_rate}')
            print('='*70)
            
            # Create model with current dropout rate
            model = Best_ConvNet(dropout_rate=dropout_rate)
            
            # Train 
            results = train_one_model(
                model=model,
                model_name=config_name,
                l2_weight=l2_weight,
                dropout_rate=dropout_rate,
                num_epochs=num_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                patience=patience,
                min_delta=min_delta,
                augmentation_type = augmentation_type
            )
            
            results_dict[config_name] = results
            results_dict[config_name]['l2_weight'] = l2_weight
            results_dict[config_name]['dropout_rate'] = dropout_rate
            
            # Collect for summary
            all_results.append({
                'L2_Weight': l2_weight,
                'Dropout_Rate': dropout_rate,
                'Best_Epoch': results['best_epoch'],
                'Train_Loss_at_Best_Epoch': results['best_train_loss'],
                'Best_Val_Loss': results['best_val_loss'],
                'Val_Accuracy_at_Best_Epoch': results['best_val_accuracy'],
                'Total_Epochs_Trained': results['num_epochs_trained']
            })
            
            # Plot individual configuration
            plot_model(config_name, results['train_losses'], results['val_losses'], 
                      results['best_epoch'], l2_weight, dropout_rate)
    
    # Save summary results to CSV
    df_summary = pd.DataFrame(all_results)
    df_summary = df_summary.sort_values('Best_Val_Loss')
    df_summary.to_csv('regularization_comparison.csv', index=False)
    
    print(f'\n✓ Regularization comparison saved to "regularization_comparison.csv"')
    
    # Print comparison summary
    print('\n' + '='*70)
    print('REGULARIZATION COMPARISON')
    print('='*70)
    print(f"{'L2 Weight':<12} {'Dropout':<10} {'Best Epoch':<12} {'Train Loss':<12} {'Val Loss':<12} {'Val Accuracy':<12}")
    print('-'*80)
    for result in df_summary.head(5).to_dict('records'):
        print(  f"{result['L2_Weight']:<12} {result['Dropout_Rate']:<10} {result['Best_Epoch']:<12} "
                f"{result['Train_Loss_at_Best_Epoch']:<12.4f} {result['Best_Val_Loss']:<12.4f} {100.*result['Val_Accuracy_at_Best_Epoch']:<12.2f}%")
    
    return results_dict

def test_augmentation_strategies(
    l2_weight=0.0,
    dropout_rate=0.5,
    num_epochs=50,
    batch_size=64,
    learning_rate=0.001,
    patience=10,
    min_delta=0.001
):
    
    augmentation_types = ['none', 'minimal', 'moderate', 'aggressive', 
                          'rotation_focused', 'crop_focused', 'elastic']
    
    results_dict = {}
    all_results = []
    
    for aug_type in augmentation_types:
        
        config_name = f"Augmentation_{aug_type}"
        
        print('\n' + '='*70)
        print(f'Testing Augmentation Strategy: {aug_type}')
        print('='*70)
        
        # Create fresh model for each test
        model = Best_ConvNet(dropout_rate=dropout_rate)
        
        # Train with this augmentation strategy
        results = train_one_model(
            model=model,
            model_name=config_name,
            l2_weight=l2_weight,
            dropout_rate=dropout_rate,
            num_epochs=num_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
            min_delta=min_delta,
            augmentation_type=aug_type
        )
        
        results_dict[config_name] = results
        
        # Collect for summary
        all_results.append({
            'Augmentation_Type': aug_type,
            'Best_Epoch': results['best_epoch'],
            'Train_Loss_at_Best_Epoch': results['best_train_loss'],
            'Best_Val_Loss': results['best_val_loss'],
            'Val_Accuracy_at_Best_Epoch': results['best_val_accuracy'],
            'Total_Epochs_Trained': results['num_epochs_trained'],
            'Overfitting_Gap': results['best_train_loss'] - results['best_val_loss']
        })
        
        # Plot individual configuration
        plot_model(config_name, results['train_losses'], 
          results['val_losses'], results['best_epoch'], aug_type=aug_type)
    
    # Save summary results to CSV
    df_summary = pd.DataFrame(all_results)
    df_summary = df_summary.sort_values('Best_Val_Loss')
    df_summary.to_csv('augmentation_comparison.csv', index=False)
    
    
    # Print comparison summary
    print('\n' + '='*70)
    print('AUGMENTATION STRATEGY COMPARISON')
    print('='*70)
    print(f"{'Strategy':<20} {'Best Epoch':<12} {'Train Loss':<12} {'Val Loss':<12} {'Val Accuracy':<12} {'Overfit Gap':<12}")
    print('-'*90)
    for result in df_summary.to_dict('records'):
        print(f"{result['Augmentation_Type']:<20} {result['Best_Epoch']:<12} "
              f"{result['Train_Loss_at_Best_Epoch']:<12.4f} {result['Best_Val_Loss']:<12.4f} "
              f"{100.*result['Val_Accuracy_at_Best_Epoch']:<12.2f}% {result['Overfitting_Gap']:<12.4f}")
     
    return results_dict

# ===================== PLOTTING FUNCTIONS =====================

def plot_model(model_name, train_losses, val_losses, best_epoch, l2_weight=None, dropout_rate=None, aug_type=None):
    
    plt.figure(figsize=(10, 6))
    
    epochs = range(len(train_losses))
    
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    
    # Mark the best epoch
    plt.axvline(x=best_epoch, color='green', linestyle='--', linewidth=1.5, 
                label=f'Best Epoch ({best_epoch})')
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    
    # Create title based on what info is provided
    if aug_type is not None:
        title = f'Augmentation: {aug_type} - Training vs Validation Loss'
    elif l2_weight is not None and dropout_rate is not None:
        title = f'L2={l2_weight}, Dropout={dropout_rate} - Training vs Validation Loss'
    else:
        title = f'{model_name} - Training vs Validation Loss'
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(f'{model_name}_loss_plot.png', dpi=300, bbox_inches='tight')
    plt.close()

# ===================== TRAIN AND TEST FINAL MODEL =====================

def train_final_model(
    l2_weight=0.0,
    dropout_rate=0.5,
    augmentation_type='moderate',
    num_epochs=50,
    batch_size=64,
    learning_rate=0.001
):
    
    print('\n' + '='*70)
    print('FINAL MODEL TRAINING WITH FULL TRAINING SET')
    print('='*70)
    print(f'Parameters: L2={l2_weight}, Dropout={dropout_rate}, Augmentation={augmentation_type}')
    print('='*70)
    
    # Load data
    train_loader, test_loader, train_dataset, test_dataset = data_loader_FashionMNIST_final_training(
        batch_size=batch_size,
        augmentation_type=augmentation_type
    )
    
    # Create model with best hyperparameters
    model = Best_ConvNet(dropout_rate=dropout_rate).to(device)
    
    # Optimizer with L2 regularization
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=l2_weight)
    
    loss_fn = nn.CrossEntropyLoss()
    
    # Track metrics
    epoch_train_losses = []
    epoch_test_losses = []
    epoch_test_accuracies = []
    
    # Training loop
    for epoch in range(num_epochs):
        print('-'*20, f'Epoch {epoch}', '-'*20)
        
        # ===== TRAINING =====
        model.train()
        epoch_train_loss = 0.0
        
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            outputs = model(data)
            loss = loss_fn(outputs, target)
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item()
        
        average_train_loss = epoch_train_loss / len(train_loader)
        epoch_train_losses.append(average_train_loss)
        
        
        model.eval()
        test_loss = 0
        correct = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                test_loss += loss_fn(outputs, target).item()
                
                probs = F.softmax(outputs, dim=1)
                pred = torch.argmax(probs, dim=1)
                correct += (pred == target).sum().item()
        
        average_test_loss = test_loss / len(test_loader)
        test_accuracy = correct / len(test_dataset)
        
        epoch_test_losses.append(average_test_loss)
        epoch_test_accuracies.append(test_accuracy)
        
        print(f"Epoch {epoch} | Train Loss: {average_train_loss:.4f}, "
              f"Test Loss: {average_test_loss:.4f}, "
              f"Test Accuracy: {100. * test_accuracy:.2f}%\n")
    
    # Final results
    final_test_accuracy = epoch_test_accuracies[-1]
    best_test_accuracy = max(epoch_test_accuracies)
    best_test_epoch = epoch_test_accuracies.index(best_test_accuracy)
    
    print('\n' + '='*70)
    print('FINAL MODEL RESULTS')
    print('='*70)
    print(f'Final Test Accuracy: {100. * final_test_accuracy:.2f}%')
    print(f'Best Test Accuracy: {100. * best_test_accuracy:.2f}% (Epoch {best_test_epoch})')
    print(f'Final Train Loss: {epoch_train_losses[-1]:.4f}')
    print(f'Final Test Loss: {epoch_test_losses[-1]:.4f}')
    print('='*70)
    
    # Plot final results
    plot_model(
        model_name=f'final_model_L2{l2_weight}_dropout{dropout_rate}',
        train_losses=epoch_train_losses,
        val_losses=epoch_test_losses,
        best_epoch=best_test_epoch,
        l2_weight=l2_weight,
        dropout_rate=dropout_rate,
        aug_type=augmentation_type
)
    
    # Save the final model
    torch.save(model.state_dict(), 'final_model.pth')
    print(f'\n✓ Final model saved to "final_model.pth"')
    
    return {
        'model': model,
        'train_losses': epoch_train_losses,
        'test_losses': epoch_test_losses,
        'test_accuracies': epoch_test_accuracies,
        'final_test_accuracy': final_test_accuracy,
        'best_test_accuracy': best_test_accuracy,
        'best_test_epoch': best_test_epoch
    }

# ===================== MAIN =====================

if __name__ == "__main__":

    start_time = time.time()
    print(f"Started at: {datetime.datetime.now()}")
    print("="*70)
    
    # Step 1: Find best model
    
    #model_results = test_all_models(num_epochs=50, batch_size=64, learning_rate=0.005, patience=10, min_delta=0.001)
    
    # Step 2: Find best regularization parameters

    #reg_results = test_regularization_and_dropout(
        #l2_weights=[0.0, 0.0001, 0.001, 0.01],
        #dropout_rates=[0.0, 0.2, 0.3, 0.5],
        #num_epochs=50,
        #batch_size=64,
        #learning_rate=0.001,
        #patience=10,
        #min_delta=0.001
    #)
    
    # Step 3:  TestFind best augmentation startagy

    aug_results = test_augmentation_strategies(
        l2_weight=0.0,      # Your best L2 weight
        dropout_rate=0.5,   # Your best dropout rate
        num_epochs=50,
        batch_size=64,
        learning_rate=0.001,
        patience=10,
        min_delta=0.001
    )

    end_time = time.time()
    elapsed_time = end_time - start_time
        
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
        
    print("="*70)
    print(f"Finished at: {datetime.datetime.now()}")
    print(f"Total time: {hours}h {minutes}m {seconds}s")
    print(f"Total time: {elapsed_time:.2f} seconds")
    print("="*70)