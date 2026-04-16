from sampling import sample
from evaluation import evaluate

import torch
import matplotlib.pyplot as plt

from torch.distributions import MultivariateNormal
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR, ExponentialLR, CosineAnnealingLR

import time



########################################################################################################################
#################### Loss Function ####################
########################################################################################################################
# Input is a batch of images
# Output is the mean loss over all images in this batch
def compute_loss(model, images, device):

    # Step 1. Calculate the output of the model for this batch
    z, log_det_J = model(images.to(device))

    # Step 2. Calculate the mean loss over all images in this batch

    # get the batch_size
    batch_size = z.size(0)

    # flatten z to fit MultivariateNormal
    flattened_dim = 3 * 32 * 32
    z_flattened = z.view(batch_size, flattened_dim).to(device)

    # Create standard normal distribution
    mean = torch.zeros(flattened_dim, device=device)
    covariance_matrix = torch.eye(flattened_dim, device=device)
    standard_normal = MultivariateNormal(mean, covariance_matrix)

    # Initialize log_likelihood list
    log_likelihoods = []

    for i in range(batch_size):
        # Calculate log_prob for each image in this batch
        log_prob = standard_normal.log_prob(z_flattened[i])

        # Calculate log_likelihood for each image
        log_likelihood = log_prob + log_det_J[i]

        log_likelihoods.append(log_likelihood)

    # Calculate mean log_likelihood
    log_likelihood_mean = torch.mean(torch.stack(log_likelihoods))

    loss = -log_likelihood_mean

    return loss



########################################################################################################################
#################### Function for plotting training Log ####################
########################################################################################################################
def plot_training_logs(training_loss_log, test_loss_log, lr_log, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # The first subplot:
    ax1.plot(training_loss_log, label='Training Loss', color='blue')
    ax1.scatter(range(len(test_loss_log)), test_loss_log, color='red', label='Test Loss', marker='o')
    ax1.set_title('Training and Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # The second subplot:
    ax2.plot(lr_log, label='Learning Rate', color='green')
    ax2.set_title('Learning Rate')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Learning Rate')
    ax2.legend()
    ax2.grid(True)

    # Set the overall title
    plt.suptitle(title)

    plt.show()



########################################################################################################################
#################### Training Function ####################
########################################################################################################################
def train(model, dataloader, test_loader, optimizer_option, lr_scheduler_option, mask_type, num_epochs, device, start_lr=1e-4):
    model.to(device)

    optimizer = None
    if optimizer_option == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=start_lr)

    elif optimizer_option == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=start_lr)

    elif optimizer_option == "rmsprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=start_lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=start_lr)

    scheduler = None
    if lr_scheduler_option == "step":
        scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    elif lr_scheduler_option == "exponential":
        scheduler = ExponentialLR(optimizer, gamma=0.9)

    elif lr_scheduler_option == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=0.0001)

    elif lr_scheduler_option == "plateau":
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

    print("######################################################################################################")
    print("Sampling Before Training:")
    print("######################################################################################################")
    sample(model, device=device)

    training_loss_log = []
    test_loss_log = []
    lr_log = []

    for epoch in range(num_epochs):
        model.train()

        ###############################################
        start_time = time.perf_counter()
        ###############################################

        total_loss = 0.0
        num_batches = 0

        for images, _ in dataloader:
            images = images.to(device)

            # Step 1 & 2: Compute output and loss
            loss = compute_loss(model, images, device)
            # Step 3. Compute the gradients of the loss function
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # Step 4. Update all parameters
            optimizer.step()
            # Step 5. Reset the gradients
            optimizer.zero_grad()

            total_loss += loss.item()
            num_batches += 1

            # Print training information after each batch:
            # if num_batches % 1 == 0:
            #     print(f'Batch: {num_batches},  Training_Loss: {loss.item():.2f}')
            # sample(model)
            # model.train()

            # BATCH END



        # Calculate training_loss of the epoch
        training_loss = total_loss / num_batches

        # update learning rate depending on the training_loss
        if scheduler is not None:
            if lr_scheduler_option == "plateau":
                scheduler.step(training_loss)
            else:
                scheduler.step()

        # get the current learning rate from optimizer
        current_lr = optimizer.param_groups[0]['lr']

        # Calculate test_loss on the entire test dataset
        test_loss = evaluate(model, test_loader, device)

        training_loss_log.append(training_loss)
        test_loss_log.append(test_loss)
        lr_log.append(current_lr)

        ###############################################
        end_time = time.perf_counter()
        elapsed_time = (end_time - start_time) / 60
        ###############################################

        # Print the training loss, test loss, lr and epoch time:
        print("######################################################################################################")
        print(f'Epoch {epoch + 1},  Training_Loss: {training_loss:.2f},  Test_Loss: {test_loss:.2f}, Current_LR: {current_lr}, Epoch_Time: {elapsed_time:.2f} min')
        print("######################################################################################################")
        # Make a sample after each epoch
        sample(model, device=device)

        # EPOCH END



    # Print Benchmark after the training
    sample(model, num_row=10, num_col=10,
           title=f'Masks: {mask_type} \n At Epoch {epoch + 1},  Training_Loss: {training_loss:.2f},  Test_Loss: {test_loss:.2f}, Current_LR: {current_lr}',
           device=device)

    # Print the plot for the training_loss_log, test_loss_log and lr_log
    plot_training_logs(training_loss_log, test_loss_log, lr_log, mask_type)

