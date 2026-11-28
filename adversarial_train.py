# imports
import time
import torch
import torchvision
import matplotlib.pyplot as plt
import pandas as pd
import os
import PIL

# constants
SEED = 42
IMG_SIZE = 32
BATCH_SIZE = 64
NUM_WORKERS = 6
LR = 0.001
EPOCHS = 10
PATIENCE = 3
BEST_MODEL_PATH = 'adversarial_best_model.pth'

class GTSRBDataset(torch.utils.data.Dataset):

    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        img_path = os.path.join(
            self.root_dir,
            self.data.iloc[idx]["Path"]
        )

        image = PIL.Image.open(img_path).convert("RGB")

        label = int(self.data.iloc[idx]["ClassId"])

        if self.transform:
            image = self.transform(image)

        return image, label


class STN(torch.nn.Module):
    def __init__(self):
        super().__init__()

        # localization network
        self.localization = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels = 3, out_channels = 8, kernel_size = 3, padding = 'same'),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size = 2, stride = 2),
            
            torch.nn.Conv2d(in_channels = 8, out_channels = 8, kernel_size = 3, padding = 'same'),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size = 2, stride = 2)
            )
        
        # flatten the network
        self.flatten = torch.nn.Flatten()

        # Regression Network
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(in_features = 8 * 8 * 8, out_features = 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 6)
            )

        # Indentity transformation initialization
        self.fc[2].weight.data.zero_()
        self.fc[2].bias.data.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, x):
        
        xs = self.localization(x) # localization network
        xs = self.flatten(xs) # flatten the data
        theta = self.fc(xs) # predicting the transformation parameters
        theta = theta.view(-1, 2, 3) # reshape to [batch size, 2, 3] as affine transformation uses a 2 x 3 parameter matrix
        grid = torch.nn.functional.affine_grid(theta, x.size(), align_corners = False) # generates the sampling grid
        x = torch.nn.functional.grid_sample(x, grid, align_corners = False) # transforms the input image using the sampling grid

        return x

    
class SimpleCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.stn = STN()

        # feature extractor block
        self.conv_block = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels = 3, out_channels = 32, kernel_size = 3, padding = 'same'),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size = 2, stride = 2), # 32 x 16 x 16
            
            torch.nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = 3, padding = 'same'),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size = 2, stride = 2), # 32 x 8 x 8

            torch.nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = 3, padding = 'same'),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size = 2, stride = 2), # 32 x 4 x 4
            )

        # classifier block
        self.linear_block = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(in_features = 32 * 4 * 4, out_features = 32),
            torch.nn.BatchNorm1d(32),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(32, 43)
            )
        
    def forward(self, x):
        x = self.stn(x)
        x = self.conv_block(x)
        x = self.linear_block(x)

        return x

# generate adversarial training examples
def generate_adversarial_images(images, labels, model, criterion, epsilon, device):

    images = images.detach().clone().to(device, non_blocking = True)
    labels = labels.to(device, non_blocking = True)

    images.requires_grad = True

    # forward pass
    predictions = model(images)
    loss = criterion(predictions, labels)

    # calculate gradients with respect to the input images
    model.zero_grad(set_to_none = True)
    loss.backward()

    data_grad = images.grad.detach()

    # convert normalized images back to [0,1]
    images_denorm = denorm(images.detach())

    # generate adversarial images in pixel space
    adversarial_images = fgsm_attack(images_denorm, epsilon, data_grad)

    # normalize adversarial images
    adversarial_images = (adversarial_images - 0.5) / 0.5

    return adversarial_images.detach()


# training step
def adversarial_train_step(dataloader, model, criterion, optimizer, device, epsilon = 0.05, alpha = 0.5):

    model.train()
    total_loss = 0.0
    total = 0
    correct = 0

    # loop over all the training examples
    for x, y in dataloader:
        x = x.to(device, non_blocking = True)
        y = y.to(device, non_blocking = True)

        model.eval() # for generating adverasarial examples.
        x_adv = generate_adversarial_images(x, y, model, criterion, epsilon, device)

        model.train() # restore training mode

        # forward pass on clean images
        clean_prediction = model(x)
        clean_loss = criterion(clean_prediction, y)

        # forward pass on adversarial images
        adv_prediction = model(x_adv)
        adv_loss = criterion(adv_prediction, y)

        # combined loss
        loss = ((1- alpha) * clean_loss + alpha * adv_loss)

        # backpropagation
        optimizer.zero_grad(set_to_none = True)
        loss.backward()
        optimizer.step()

        # calculatin the loss and the accuracy
        total_loss += loss.item() * y.size(0)
        preds = torch.argmax(clean_prediction, dim = 1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total

# validation/test step
def val_step(dataloader, model, criterion, device):

    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    # calculating the loss and the accuracy
    with torch.no_grad():

        # loop over all the validation/test examples
        for x, y in dataloader:
            x = x.to(device, non_blocking = True)
            y = y.to(device, non_blocking = True)

            # forward pass
            prediction = model(x)
            loss = criterion(prediction, y)

            # calculating the loss and the accuracy
            total_loss += loss.item() * y.size(0)
            preds = torch.argmax(prediction, dim = 1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


# fgsm attack
def fgsm_attack(image, epsilon, data_grad):

    # collect the element wise sign of data gradients
    sign_data_grad = data_grad.sign()

    # corrupt the image by adjusting the pixel value of the input image along the sign of the gardient
    corrupt_image = image + epsilon * sign_data_grad

    # keep the value of the image between 0 and 1
    corrupt_image = torch.clamp(corrupt_image, 0, 1)

    return corrupt_image
            
# restore tensors to their orginal scale
def denorm(batch, mean = [0.5,0.5,0.5], std = [0.5,0.5,0.5]):

    if isinstance(mean, list):
        mean = torch.tensor(mean).to(device, non_blocking = True)
        
    if isinstance(std, list):
        std = torch.tensor(std).to(device, non_blocking = True)

    return batch * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)
        

# test fgsm
def fgsm_test_step(dataloader, model, criterion, epsilon, device):

    model.eval()
    total = 0
    correct = 0
    adv_examples = []

    # loop over all the test set examples
    for x, y in dataloader:
        x = x.to(device, non_blocking = True)
        y = y.to(device, non_blocking = True)

        x.requires_grad = True

        # forward pass
        prediction = model(x)
        loss = criterion(prediction, y)

        model.zero_grad(set_to_none = True)
        loss.backward()

        # calculate the data grad
        data_grad = x.grad.data

        # restore images to their original scale
        x_denorm = denorm(x)

        # fgsm attck
        corrupt_data = fgsm_attack(x_denorm, epsilon, data_grad)

        # apply normalization
        corrupt_data_norm = (corrupt_data - 0.5) / 0.5

        # make predictions
        with torch.no_grad():
            final_prediction = model(corrupt_data_norm)
            preds = torch.argmax(final_prediction, dim = 1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        # save some adversarial examples for visualization
        if len(adv_examples) < 5:
            for i in range(min(5 - len(adv_examples), y.size(0))):
                adv_examples.append((y[i].item(), preds[i].item(), corrupt_data[i].detach().cpu().permute(1, 2, 0).numpy()))

    return correct / total, adv_examples

# plotting accuracy vs epsilon graph
def plot_fn(epsilon, accuracy):

    plt.figure(figsize=(5,5))
    plt.plot(epsilon, accuracy, marker = 'x')
    plt.title("Accuracy vs Epsilon")
    plt.xlabel("Epsilon")
    plt.ylabel("Accuracy")
    plt.grid()
    plt.savefig('./plots/adv_training_accuracy_vs_epsilon.png')
    plt.close()


# plotting adversarial examples for different epsilon values
def disp_adv_examples(epsilon, examples):

    count = 0
    plt.figure(figsize=(8,10))

    for i in range(len(epsilon)):
        for j in range(len(examples[i])):
            count += 1
            plt.subplot(len(epsilon), len(examples[0]), count)

            if j == 0:
                plt.ylabel(f'Eps: {epsilon[i]}')
            orig, adv, ex = examples[i][j]
            plt.title(f'R: {orig} --> A: {adv}')
            plt.imshow(ex, cmap = "gray")
            
    plt.tight_layout()
    plt.savefig('./plots/adv_training_adv_examples.png')
    plt.close()

if __name__ == '__main__':

    # basic setup
    script_start_time = time.time() # script start time
    os.makedirs("plots", exist_ok=True) # creating a plots folder
    print("Torch version:", torch.__version__) # torch version
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu" # setting the device
    print("Device used:", device)

    # transorm
    train_transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(IMG_SIZE), # resize the image
        torchvision.transforms.CenterCrop(IMG_SIZE), # center to the central image region of size IMG_SIZE x IMG_SIZE
        torchvision.transforms.RandomRotation(degrees = 10),
        torchvision.transforms.ColorJitter(brightness = 0.2, contrast = 0.2, saturation = 0.2),
        torchvision.transforms.ToTensor(), 
        torchvision.transforms.Normalize((0.5, 0.5, 0.5),(0.5, 0.5, 0.5)) # noramlize the image
        ])

    
    val_transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize(IMG_SIZE), # resize the image
        torchvision.transforms.CenterCrop(IMG_SIZE), # center to the central image region of size IMG_SIZE x IMG_SIZE
        torchvision.transforms.ToTensor(), 
        torchvision.transforms.Normalize((0.5, 0.5, 0.5),(0.5, 0.5, 0.5)) # noramlize the image
        ])

    # create 90-10 train/val split and a test dataset
    generator = torch.Generator().manual_seed(SEED) # for generating the same train-val split each time
    
    train_dataset_full = GTSRBDataset(csv_file="data/gtsrb/Train.csv",root_dir="data/gtsrb",transform=train_transform)
    val_dataset_full = GTSRBDataset(csv_file="data/gtsrb/Train.csv",root_dir="data/gtsrb",transform=val_transform)
    test_dataset = GTSRBDataset(csv_file="data/gtsrb/Test.csv",root_dir="data/gtsrb",transform=val_transform)
    
    train_size = int(0.9 * len(train_dataset_full)) # calculating the train dataset size
    val_size = len(train_dataset_full) - train_size # calculating the test dataset size

    indices = torch.randperm(len(train_dataset_full), generator = generator).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    train_dataset = torch.utils.data.Subset(train_dataset_full, train_indices)
    val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)

    # displaying the number of images in the training, test dataset
    print("Number of images in the training set:", len(train_dataset))
    print("Number of images in the validation set", len(val_dataset))
    print("Number of images in the test set:", len(test_dataset))

    # train loader
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size = BATCH_SIZE, shuffle = True, num_workers = NUM_WORKERS, pin_memory = True, persistent_workers = True, prefetch_factor = 2)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size = BATCH_SIZE, shuffle = False, num_workers = NUM_WORKERS, pin_memory = True, persistent_workers = True, prefetch_factor = 2)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size = BATCH_SIZE, shuffle = False, num_workers = NUM_WORKERS, pin_memory = True, persistent_workers = True, prefetch_factor = 2)

    # checking the shape of a batch of images and labels
    for x, y in train_loader:
        print("Shape of a batch of images:", x.shape)
        print("Shape of a batch of labels:", y.shape)
        break

    # creating model, criterion and optimizer
    model = SimpleCNN().to(device, non_blocking = True)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.NAdam(model.parameters(), lr = LR)

    # training the classifier
    print("\nTraining the image classifier model")
    best_loss = float('inf')
    es_counter = 0

    # performing one training and validation step EPOCH times
    for epoch in range(EPOCHS):
        train_loss, train_acc = adversarial_train_step(train_loader, model, criterion, optimizer, device, epsilon = 0.05, alpha = 0.5)
        val_loss, val_acc = val_step(val_loader, model, criterion, device)

        print(f"\nEpoch: {epoch + 1}")
        print(f"Trainig loss: {train_loss:.4f} || Training accuracy: {train_acc * 100:.2f}%")
        print(f"Validation loss {val_loss:.4f} || Validation accuracy: {val_acc * 100:.2f}%")

        # saving the model if the validation loss decreases. Resetting early stopping counter as well
        if val_loss < best_loss:
            best_loss = val_loss # update the best loss
            es_counter = 0 # reset early stopping counter
            torch.save(model.state_dict(), BEST_MODEL_PATH) # saving the model
            print("\nValidation loss decreased. Early stopping counter is 0. Saving the model:", BEST_MODEL_PATH)

        # increment early stopping counter if the validation loss does not decrease
        else:
            es_counter += 1 # increment ealy stopping counter
            print("\nValidation loss did not decrease. Incrementing the early stopping counter to:", es_counter)

            # stop training if early stopping counter crosses patience threashold
            if es_counter >= PATIENCE:
                print(f"Loss has not decreased for {PATIENCE} epochs. Early stopping has triggered. Stopping the model training")
                break

    print("The image classifer model is trained")

    # loading the best model and evaluating the performance on the test set
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location = device, weights_only = True)) # loading the best model
    print("\nBest model has been loaded")

    # clean test set evaluation
    print("\nTest set evaluation")
    _, test_clean_acc = val_step(test_loader, model, criterion, device)
    print(f"Clean test accuracy: {test_clean_acc * 100:.2f}%")

    # FGSM attack evaluation on the test set
    epsilon = [0, 0.05, 0.1, 0.15, 0.2]
    test_fgsm_accuracies = []
    examples = []

    print("\nFGSM test evaluation")

    for eps in epsilon:
        accuracy, adv_examples = fgsm_test_step(test_loader, model, criterion, eps, device)
        test_fgsm_accuracies.append(accuracy)
        examples.append(adv_examples)
        print(f"Epsilon: {eps} || FGSM test accuracy: {accuracy * 100:.2f}%")

    # plotting accuracy vs epsilon
    plot_fn(epsilon, test_fgsm_accuracies)

    # displaying adversarial examples
    disp_adv_examples(epsilon, examples)


    # plotting the accuracy vs epsilon plot
    plot_fn(epsilon, test_fgsm_accuracies)

    # displaying adv examples
    disp_adv_examples(epsilon, examples)
        
    script_end_time = time.time() # script end time
    print(f"\nScript execution time: {script_end_time - script_start_time:.2f} seconds")
