import itertools
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, Subset, Dataset, random_split
import matplotlib.pyplot as plt
import pandas as pd
import os
from PIL import Image


# A global variable to control the shuffle of training_loader for all datasets:

# for interpolation
# training_loader_schuffle = False
# for training
training_loader_schuffle = True

########################################################################################################################
#################### A Class for CelebA Dataset ####################
########################################################################################################################
class CelebADataset(Dataset):
    def __init__(self, img_dir, csv_file, transform=None, attribute_idx=None, attribute_value=None):
        self.img_dir = img_dir
        self.transform = transform
        self.attributes = pd.read_csv(csv_file)

        if attribute_idx is not None and attribute_value is not None:
            # from the column corresponding to attribute_idx
            # choose the rows whose value are equal to attribute_value
            self.attributes = self.attributes[self.attributes.iloc[:, attribute_idx] == attribute_value]

    def __len__(self):
        return len(self.attributes)

    def __getitem__(self, idx):
        img_name = os.path.join(self.img_dir, self.attributes.iloc[idx, 0])
        image = Image.open(img_name)

        if self.transform:
            image = self.transform(image)

        attributes = self.attributes.iloc[idx, 1:].values.astype('int')

        return image, attributes



########################################################################################################################
#################### dataloader for celebA ####################
########################################################################################################################
# After the transformation, each image has the size of 3*32*32
def create_dataset_celeba(batch_size=128, attribute_idx=None, attribute_value=None, train_ratio=0.9):
    transform = transforms.Compose([
        # resize from 218*178 to 256*256
        transforms.Resize(256),
        # cut the area 224*224 from center of the image
        transforms.CenterCrop(224),
        # resize from 256*256 to 32*32
        transforms.Resize(128),
        # normalize from [0, 255] to [0, 1]
        transforms.ToTensor(),
        # normalize from [0, 1] to [-1, 1]
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # set the directory to the images and the attribute-file
    data_dir = 'data/celeba'
    img_dir = os.path.join(data_dir, 'img_align_celeba')
    csv_file = os.path.join(data_dir, 'list_attr_celeba.csv')

    # load the dataset from directory defined above:
    full_dataset = CelebADataset(img_dir=img_dir, csv_file=csv_file, transform=transform,
                                 attribute_idx=attribute_idx,
                                 attribute_value=attribute_value)

    # set random seed for reproducibility
    torch.manual_seed(89)

    # split the dataset with train_ratio:
    train_size = int(train_ratio * len(full_dataset))
    test_size = len(full_dataset) - train_size
    training_data, test_data = random_split(full_dataset, [train_size, test_size])

    # create dataloader:
    training_loader = DataLoader(training_data, batch_size=batch_size, shuffle=training_loader_schuffle)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return training_loader, test_loader



########################################################################################################################
#################### filter for mnist and cifar (they have label, while celeba doesn't) ####################
########################################################################################################################
def get_specific_class(dataset, class_label=None):
    if class_label is None:
        # if class_label=None, return all datapoints in the dataset
        return dataset
    else:
        # if a specific class_label is entered, return only the subset of this class
        indices = []
        for i, (img, label) in enumerate(dataset):
            if label == class_label:
                indices.append(i)
    return Subset(dataset, indices)

########################################################################################################################
#################### dataloader for mnist ####################
########################################################################################################################
# mnist contains 70000 images in 10 classes
# original image size is 1*28*28
# image size after transformation is 3*32*32

# different from task_01, we don't flatten in the transform here, because we want to use convolutional layers
def create_dataset_mnist(batch_size, class_label=None):
    # define the transform:
    transform = torchvision.transforms.Compose([
        # expand to 3 channels
        transforms.Grayscale(num_output_channels=3),
        # resize to 32 * 32
        transforms.Resize((32, 32)),
        # normalize from [0, 255] to [0, 1]
        transforms.ToTensor(),
        # normalize from [0, 1] to [-1, 1]
        transforms.Normalize((0.5,), (0.5,))
    ])

    # load the dataset:
    training_data = torchvision.datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_data = torchvision.datasets.MNIST(root="data", train=False, download=True, transform=transform)

    # filter with class_label:
    training_data = get_specific_class(training_data, class_label)
    test_data = get_specific_class(test_data, class_label)

    # create dataloader:
    training_loader = DataLoader(training_data, batch_size=batch_size, shuffle=training_loader_schuffle)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return training_loader, test_loader

########################################################################################################################
#################### dataloader for cifar ####################
########################################################################################################################
# cifar-10 contains 60000 images in 10 classes, each class has 6000 images
# original image size is 3*32*32
# image size after transformation is 3*32*32
def create_dataset_cifar(batch_size, class_label=None):
    # define the transform:
    transform = torchvision.transforms.Compose([
        transforms.Resize((128, 128)),
        # normalize from [0, 255] to [0, 1]
        torchvision.transforms.ToTensor(),
        # normalize from [0, 1] to [-1, 1]
        torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # load the dataset:
    training_data = torchvision.datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
    test_data = torchvision.datasets.CIFAR10(root="data", train=False, download=True, transform=transform)

    # filter with class_label:
    training_data = get_specific_class(training_data, class_label)
    test_data = get_specific_class(test_data, class_label)

    # create dataloader:
    training_loader = DataLoader(training_data, batch_size=batch_size, shuffle=training_loader_schuffle)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return training_loader, test_loader


########################################################################################################################
#################### dataloader for mnist and cifar ####################
########################################################################################################################
def create_dataset(dataset_name, batch_size=None, class_label=None):
    # print(batch_size)
    if dataset_name == "mnist":
        return create_dataset_mnist(batch_size or 300, class_label)
    elif dataset_name == "cifar":
        return create_dataset_cifar(batch_size or 500, class_label)
    else:
        raise ValueError("Please Check the name you entered.")

########################################################################################################################
#################### visulization for mnist and cifar with label ####################
########################################################################################################################
def visualize_dataset_with_label(dataloader, num_row=4, num_col=4, title=None):

    # 0. Get the class names:
    if hasattr(dataloader.dataset, 'classes'):
        # in this case, the dataset is not filtered,
        # i.e. dataloader.dataset is the original dataset
        class_names = dataloader.dataset.classes
    else:
        # in this case, the dataset is filtered and
        # therefore training_loader.dataset is the Subset of the original dataset
        # training_loader.dataset.dataset is the original dataset
        class_names = dataloader.dataset.dataset.classes

    # 1. Prepare the images and their corresponding labels:
    images, labels = [], []
    # get num_row * num_col images from dataloader
    for img, label in itertools.islice(iter(dataloader), num_row * num_col):
        # img is a batch of images, we take the first image from the batch, same for the label
        images.append(img[0])
        labels.append(label[0])
    images = torch.stack(images)

    # 2. Create the grid of images
    grid = torchvision.utils.make_grid(images, nrow=num_col, padding=1, pad_value=0)
    # from  [-1, 1] back to [0, 1] to fit imshow
    grid = (grid + 1) / 2
    # permute the order (C, H, W) to (H, W, C) to fit matplotlib
    np_grid = grid.permute(1, 2, 0).numpy()

    # 3. Show the grid
    fig, ax = plt.subplots(figsize=(num_col * 2.5, num_row * 2.5))
    ax.imshow(np_grid)
    if title:
        ax.set_title(title, fontsize=25)
    ax.axis('off')

    # 4. Add labels to the images
    img_height = np_grid.shape[0] // num_row
    img_width = np_grid.shape[1] // num_col
    for i, label in enumerate(labels):
        row = i // num_col
        col = i % num_col
        x_pos = col * img_width + img_width / 2
        y_pos = row * img_height + img_height - img_height / 6
        ax.text(x_pos, y_pos, class_names[label], ha='center', va='top', fontsize=20, color='red')

    plt.show()



########################################################################################################################
#################### visulization without label ####################
########################################################################################################################
def visualize_dataset(dataloader, num_row=1, num_col=5, title=None):


    # 1. Prepare the images:
    images, labels = [], []
    # get num_row * num_col images from dataloader
    for img, label in itertools.islice(iter(dataloader), num_row * num_col):
        # img is a batch of images, we take the first image from the batch
        images.append(img[0])
    images = torch.stack(images)

    # 2. Create the grid of images
    grid = torchvision.utils.make_grid(images, nrow=num_col, padding=1, pad_value=0)
    # from  [-1, 1] back to [0, 1] to fit imshow
    grid = (grid + 1) / 2
    # permute the order (C, H, W) to (H, W, C) to fit matplotlib
    np_grid = grid.permute(1, 2, 0).numpy()

    # 3. Show the grid
    plt.figure(figsize=(num_col * 2.5, num_row * 2.5))  # num_col affects width, num_row affects height
    plt.imshow(np_grid)
    if title:
        plt.title(title, fontsize=25)
    plt.axis('off')
    plt.show()



########################################################################################################################
#################### test celebA ####################
########################################################################################################################

# training_loader, test_loader = create_dataset_celeba(attribute_idx=16, attribute_value=-1)
# visualize_dataset(test_loader, num_row=10, num_col=10)


