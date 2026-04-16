import torch
from torch.distributions import MultivariateNormal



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
#################### Function for calculation test loss ####################
########################################################################################################################
def evaluate(model, test_loader, device):

    model.eval()
    model.to(device)

    total_loss = 0.0
    total_num_images = 0

    with torch.no_grad():
        for images, _ in test_loader:
            # Compute the mean loss for the current batch
            loss = compute_loss(model, images.to(device), device)

            # loss.item() is the mean loss of a batch
            # images.size(0) is the batch size
            total_loss += loss.item() * images.size(0)
            total_num_images += images.size(0)

    # Calculate the mean loss over all batches
    mean_loss = total_loss / total_num_images
    return mean_loss
