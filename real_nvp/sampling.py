from datasets import visualize_dataset
import torch
from torch.utils.data import TensorDataset, DataLoader



def sample(model, num_row=1, num_col=5, title=None, device=None):

    model.eval()
    model.to(device)

    num_samples = num_row * num_col

    # sample from standard normal distribution，size is [num_samples, 3, 32, 32]
    random_samples = torch.randn(num_samples, 3, 32, 32).to(device)

    # Create a dataset, the labels are all 0, since labels are not needed
    dataset = TensorDataset(random_samples, torch.zeros(num_samples))

    # Create a dataloader, each batch has only one sample
    # this is due to the visualize_dataset() function in datasets.py
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    generated_images = []

    with torch.no_grad():
        for batch in dataloader:
            image = batch[0].to(device)
            generated, _ = model.inverse(image)
            generated_images.append(generated.cpu().squeeze(0))

    # generated_stack is of size [num_samples, 3, 32, 32]
    generated_stack = torch.stack(generated_images)

    ####################################################################################################################
    # The generated images may contain pixels, which value exceeds the range [-1, 1]
    generated_stack = torch.clamp(generated_stack, min=-1, max=1)
    ####################################################################################################################

    # Create a dataset, the labels are all 0, since labels are not needed
    generated_dataset = TensorDataset(generated_stack, torch.zeros(num_samples))

    # Create a dataloader, each batch has only one sample
    # this is due to the visualize_dataset() function in datasets.py
    generated_loader = DataLoader(generated_dataset, batch_size=1, shuffle=False)

    # use visualize_dataset from datasets.py to show the grid
    visualize_dataset(generated_loader, num_row=num_row, num_col=num_col, title=title)


