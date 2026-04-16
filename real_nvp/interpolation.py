import torch
import matplotlib.pyplot as plt
import numpy as np

import cv2

########################################################################################################################
####################  ####################
########################################################################################################################
def visualize_single_image(image):
    image_to_show = image

    # from  [-1, 1] back to [0, 1] to fit imshow
    image_to_show = (image_to_show + 1) / 2

    # permute the order (C, H, W) to (H, W, C) to fit matplotlib
    image_to_show = image_to_show.permute(1, 2, 0)

    # device (cpu or gpu) doesn't matter for torch.clamp()
    image_to_show = torch.clamp(image_to_show, min=0, max=1)

    # use .numpy() to convert to numpy array
    # use .cpu() to move to cpu
    plt.imshow(image_to_show.numpy())
    plt.axis('off')
    plt.show()

########################################################################################################################
####################  ####################
########################################################################################################################
def get_single_specific_image(data_loader, index):

    # current_index is the global index in the entire dataset
    # it tracks the beginning of each batch
    current_index = 0

    for images, label in data_loader:
        # if the index falls between the beginning and the end of the current batch
        if current_index <= index < current_index + len(images):
            # idx_in_batch is the local index in this batch
            idx_in_batch = index - current_index
            return images[idx_in_batch], label[idx_in_batch]

        # after each iteration, the length of a batch is added to current_index
        current_index += len(images)

    raise IndexError("Index out of range of DataLoader")


########################################################################################################################
####################  ####################
########################################################################################################################
def forward_pass(model, image, device):

    # notice that "image.to(device)" doesn't happen in place,
    # while "model.to(device)" happens in place
    image = image.to(device)  # assignment is necessary!

    model.to(device)

    model.eval()

    with torch.no_grad():
        z, _ = model.forward(image.unsqueeze(0))
        z = z.squeeze(0)  # remove batch dimension

    # z is on GPU
    return z

########################################################################################################################
####################  ####################
########################################################################################################################
def inverse_pass(model, z, device):

    # notice that "image.to(device)" doesn't happen in place,
    # while "model.to(device)" happens in place
    z = z.to(device)  # assignment is necessary!

    model.to(device)

    model.eval()

    with torch.no_grad():
        image, _ = model.inverse(z.unsqueeze(0))
        image = image.squeeze(0)  # remove batch dimension
        image = image.cpu()

    # image is on cpu
    return image

########################################################################################################################
####################  ####################
########################################################################################################################
def get_specific_z(data_loader, index, model, device):

    image, _ = get_single_specific_image(data_loader, index)

    z = forward_pass(model, image, device)

    return z


########################################################################################################################
####################  ####################
########################################################################################################################
def interpolate_stepwise(z_1, z_2, step_size, file_name, model, device):


    save_path = f'videos/{file_name}.mp4'   # assumes there is a folder in the project directory
    frame_size = (640, 640)                 # size of each frame
    frame_rate = 300                        # frames per second

    images = []

    with torch.no_grad():

        # generate frames:
        for i in range(step_size + 1):

            # alpha is the ratio, which describes "how far" z_1 is transformed to z_2
            alpha = i / step_size
            interpolated_z = (1 - alpha) * z_1 + alpha * z_2

            # generate image from latent variable using inverse pass of the model
            interpolated_img, _ = model.inverse(interpolated_z.unsqueeze(0).to(device))

            # process the image to be fit for the video
            img = interpolated_img.squeeze(0).cpu()
            img = (img + 1) / 2
            img = img.permute(1, 2, 0).numpy()
            # Permutation of colors
            # Since the default order of colors in cv is Blue, Green, Red
            img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, frame_size)
            images.append(img)

    # create the video file
    video = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), frame_rate, frame_size)
    for img in images:
        video.write(img)
    video.release()

########################################################################################################################
####################  ####################
########################################################################################################################
def interpolate_elementwise_per_channel(z_1, z_2, file_name, model, device):

    save_path = f'videos/{file_name}.mp4'
    frame_size = (640, 640)
    frame_rate = 300

    images = []

    with torch.no_grad():

        # the number of elements in z_1:
        total_elements = z_1.numel()    # 3*32*32
        # starting from z_1
        z_current = z_1.clone()

        # generate frames:
        # i is the order of the element, not index
        for i in range(total_elements + 1):
            # skip i == 0
            if i > 0:
                # transform the 1-dimensional index (i - 1) to the shape of z_1
                idx = np.unravel_index(i - 1, z_1.shape)
                # replace the element with index idx
                z_current[idx] = z_2[idx]

            # generate image from latent variable using inverse pass of the model
            interpolated_img, _ = model.inverse(z_current.unsqueeze(0).to(device))

            # process the image to be fit for the video
            img = interpolated_img.squeeze(0).cpu()
            img = (img + 1) / 2
            img = img.permute(1, 2, 0).numpy()
            img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, frame_size)
            images.append(img)

    # create the video file
    video = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), frame_rate, frame_size)
    for img in images:
        video.write(img)
    video.release()


########################################################################################################################
####################  ####################
########################################################################################################################
def interpolate_elementwise_all_channels(z_1, z_2, file_name, model, device):

    save_path = f'videos/{file_name}.mp4'
    frame_size = (640, 640)
    frame_rate = 100    # fps is 1/3 of "per channel", because now we replace for three channels at once

    images = []
    with torch.no_grad():
        total_elements = z_1[0].numel()
        z_current = z_1.clone()


        for i in range(total_elements + 1):
            if i > 0:
                # idx is a two-dimensional index, its shape is 32*32
                idx = np.unravel_index(i - 1, z_1[0].shape)
                # replace the elements of all channels on the same position:
                z_current[:, idx[0], idx[1]] = z_2[:, idx[0], idx[1]]


            interpolated_img, _ = model.inverse(z_current.unsqueeze(0).to(device))

            img = interpolated_img.squeeze(0).cpu()
            img = (img + 1) / 2
            img = img.permute(1, 2, 0).numpy()
            img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, frame_size)
            images.append(img)


    video = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), frame_rate, frame_size)
    for img in images:
        video.write(img)
    video.release()



########################################################################################################################
####################  ####################
########################################################################################################################
def interpolate(z_1, z_2, file_name, method, model, device, step_size=3 * 32 * 32):
    if method == "stepwise":
        interpolate_stepwise(z_1, z_2, step_size, file_name, model, device)

    elif method == "elementwise_per_channel":
        interpolate_elementwise_per_channel(z_1, z_2, file_name, model, device)

    elif method == "elementwise_all_channels":
        interpolate_elementwise_all_channels(z_1, z_2, file_name, model, device)

    else:
        raise ValueError("Please Check the method you entered.")