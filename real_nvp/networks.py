import torch
import torch.nn as nn
import numpy as np


########################################################################################################################
#################### Affine Coupling Layer ####################
########################################################################################################################
class AffineCouplingLayer(nn.Module):
    def __init__(self, mask_type='random'):

        super(AffineCouplingLayer, self).__init__()

        # Create A mask for this layer
        self.mask = self.create_mask(mask_type)


        ################################################################################################################
        #################### Network s for scaling ####################
        ################################################################################################################

        self.s = nn.Sequential(

            # The 1. convolutional layer, size of each channel is unchanged
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),

            # resize each channel from 32*32 to 16*16
            nn.AvgPool2d(kernel_size=2),

            # The 2. convolutional layer, size of each channel is unchanged
            nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            # resize each channel from 16*16 to 8*8
            nn.AvgPool2d(kernel_size=2),



            # size of each input: 16*8*8
            ############################################################################
            nn.Flatten(),

            # The 1. fully connected layer
            nn.Linear(16 * 8 * 8, 1000, bias=False),
            torch.nn.BatchNorm1d(1000),
            nn.ReLU(),

            # Output Layer
            nn.Linear(1000, 3 * 32 * 32, bias=False),
            # The choice of activation function is critical
            # The generated images will be full of colorful pixels if using nn.Tanh() here
            nn.Sigmoid(),

            nn.Unflatten(1, (3, 32, 32))
        )

        ################################################################################################################
        #################### Network t for translation ####################
        ################################################################################################################

        self.t = nn.Sequential(

            # The 1. convolutional layer, size of each channel is unchanged
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),

            # resize each channel from 32*32 to 16*16
            nn.AvgPool2d(kernel_size=2),

            # The 2. convolutional layer, size of each channel is unchanged
            nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            # resize each channel from 16*16 to 8*8
            nn.AvgPool2d(kernel_size=2),



            # size of each input: 16*8*8
            ############################################################################
            nn.Flatten(),

            # The 1. fully connected layer
            nn.Linear(16 * 8 * 8, 1000, bias=False),
            torch.nn.BatchNorm1d(1000),
            nn.ReLU(),

            # Output Layer
            nn.Linear(1000, 3 * 32 * 32, bias=False),
            # The choice of this activation function is also critical
            # with nn.Tanh() for translation we can enhance the expressiv-ability of the model
            nn.Tanh(),

            nn.Unflatten(1, (3, 32, 32))
        )

    ####################################################################################################################
    #################### function to generate a mask for this Affine Coupling Layer ####################
    ####################################################################################################################
    # mask_type indicates where are the ones
    def create_mask(self, mask_type):

        # chessboard type:
        if mask_type == 'chessboard_even':
            mask = torch.from_numpy(np.indices((32, 32)).sum(axis=0) % 2)
            # copy a 32*32 mask to all 3 channels
            mask = mask.float().repeat(3, 1, 1)
        elif mask_type == 'chessboard_odd':
            mask = 1 - torch.from_numpy(np.indices((32, 32)).sum(axis=0) % 2)
            mask = mask.float().repeat(3, 1, 1)

        # half-split (lower and upper) type:
        elif mask_type == "half_lower":
            mask = torch.ones(3, 32, 32)
            mask[:, :16, :] = 0
        elif mask_type == "half_upper":
            mask = torch.ones(3, 32, 32)
            mask[:, 16:, :] = 0

        # half-split (left and right) type:
        elif mask_type == "half_left":
            mask = torch.ones(3, 32, 32)
            mask[:, :, 16:] = 0
        elif mask_type == "half_right":
            mask = torch.ones(3, 32, 32)
            mask[:, :, :16] = 0

        # random type:
        elif mask_type == "random":
            mask = torch.randint(0, 2, (32, 32))
            mask = mask.float().repeat(3, 1, 1)

        # channel-wise type:
        elif mask_type == "channel_1":
            mask = torch.zeros(3, 32, 32)
            mask[0, :, :] = 1
        elif mask_type == "channel_2":
            mask = torch.zeros(3, 32, 32)
            mask[1, :, :] = 1
        elif mask_type == "channel_3":
            mask = torch.zeros(3, 32, 32)
            mask[2, :, :] = 1

        else:
            raise ValueError("Wrong name for the mask!")
        return mask

    ####################################################################################################################
    #################### forward pass of this layer ####################
    ####################################################################################################################
    def forward(self, x):
        b = self.mask.to(x.device)

        # the ones in the mask represents the pixels of the unchanged part
        x_1 = b * x
        x_2 = (1 - b) * x

        s_x_1 = self.s(x_1)
        t_x_1 = self.t(x_1)

        # In the output of s and t, some elements,
        # which are not corresponding to x_2, may not be 0
        # therefore we need to multiply with (1 - b)
        scaling = (1 - b) * torch.exp(s_x_1)
        translation = (1 - b) * t_x_1

        y_1 = x_1
        y_2 = x_2 * scaling + translation

        # The following commented code is wrong:
        # log_det_J = torch.sum(scaling)
        # It will accidentally calculate the sum of log_det_J of all images in one batch.
        # log_det_J = torch.sum(scaling, dim=[1, 2, 3])  # calculate log_det_J for each image separately
        # 注意这里应该对scaling的对数进行求和！！！或者说是对s(x_1)中对应到mask中0的元素进行求和
        log_det_J = torch.sum((1 - b) * s_x_1, dim=[1, 2, 3])

        return (y_1 + y_2), log_det_J

    ####################################################################################################################
    #################### inverse pass of this layer ####################
    ####################################################################################################################
    def inverse(self, y):
        b = self.mask.to(y.device)

        y_1 = b * y
        y_2 = (1 - b) * y

        inverse_scaling = (1 - b) * torch.exp(-self.s(y_1))
        translation = (1 - b) * self.t(y_1)

        x_1 = y_1
        x_2 = (y_2 - translation) * inverse_scaling

        # we don't need log_det_J of the inverse transformation
        return (x_1 + x_2), 0




########################################################################################################################
#################### Rescaling Layer ####################
########################################################################################################################
class RescalingLayer(nn.Module):
    def __init__(self):
        super(RescalingLayer, self).__init__()

        # the s parameters are learnable
        # self.log_scale has a size of (3, 32, 32)
        # Each pixel has its own s
        self.log_scale = nn.Parameter(torch.zeros(3, 32, 32))

    def forward(self, x):

        scale = torch.exp(self.log_scale)
        y = x * scale

        # Calculate log_det_J
        log_det_J = torch.sum(self.log_scale)

        return y, log_det_J

    def inverse(self, y):
        scale = torch.exp(self.log_scale)
        x = y / scale

        return x, 0


########################################################################################################################
#################### RealNVP Model ####################
########################################################################################################################
class RealNVP(nn.Module):
    def __init__(self, mask_type, autoencoder):
        super(RealNVP, self).__init__()

        self.autoencoder = autoencoder
        for param in self.autoencoder.parameters():
            param.requires_grad = False

        # The mask types for each layer:
        if mask_type == "chessboard":
            self.masks = ["chessboard_even", "chessboard_odd", "chessboard_even", "chessboard_odd"]
        elif mask_type == "half":
            self.masks = ["half_lower", "half_upper", "half_lower", "half_upper"]
        elif mask_type == "random":
            self.masks = ["random", "random", "random", "random"]
        elif mask_type == "mix":
            self.masks = ["chessboard_even", "chessboard_odd", "channel_1", "channel_2", "channel_3", "half_left", "half_right"]

        elif mask_type == "mix_01":
            self.masks = ["half_lower", "channel_1", "half_upper", "channel_2", "half_left", "channel_3", "half_right"]

        elif mask_type == "mix_02":
            self.masks = ["half_lower", "channel_1", "half_upper", "channel_2", "half_left", "channel_3", "half_right",
                          "half_right", "channel_3", "half_left", "channel_2", "half_upper", "channel_1", "half_lower"]

        # The best mask list:
        elif mask_type == "mix_03":
            self.masks = ["half_left", "half_right",
                          "channel_1", "channel_2", "channel_3",
                          "half_lower", "half_upper",
                          "channel_1", "channel_2", "channel_3",
                          "half_left", "half_right"]

        elif mask_type == "mix_04":
            self.masks = ["half_left", "half_right",
                          "channel_1", "channel_2", "channel_3",
                          "half_lower", "half_upper",
                          "chessboard_even", "chessboard_odd",
                          "channel_1", "channel_2", "channel_3",
                          "half_left", "half_right",
                          "chessboard_odd", "chessboard_even"]

        elif mask_type == "mix_05":
            self.masks = ["half_left", "half_right",
                          "channel_1", "channel_2", "channel_3",
                          "half_lower", "half_upper",
                          "channel_3", "channel_2", "channel_1",
                          "half_right", "half_left",
                          ############################################
                          "half_lower", "half_upper",
                          "channel_1", "channel_2", "channel_3",
                          "half_left", "half_right",
                          "channel_3", "channel_2", "channel_1",
                          "half_upper", "half_lower"
                          ]

        else:
            raise ValueError("Wrong name for the mask type!")

        # Create Layers:
        self.layers = nn.ModuleList()
        for mask in self.masks:
            self.layers.append(AffineCouplingLayer(mask_type=mask))

        # Add an extra rescaling layer:
        self.rescaling_layer = RescalingLayer()

        # Initialize a learnable parameter with the same size as the input
        # It performs a translation after all layers.
        self.learnable_bias = nn.Parameter(torch.zeros(3, 32, 32))


    def forward(self, x):
        with torch.no_grad():
            x = self.autoencoder.encoder(x)

        log_det_J = 0

        # 1. pass through all affine coupling layers
        for layer in self.layers:
            x, ldj = layer.forward(x)
            log_det_J += ldj

        ############################################################
        # 2. pass through the rescaling layer
        x, ldj = self.rescaling_layer.forward(x)
        log_det_J += ldj
        ############################################################

        # 3. add the learnable bias to the output after all layers
        x = x + self.learnable_bias

        return x, log_det_J

    def inverse(self, y):
        log_det_J = 0

        # 3. subtract the learnable bias to the output after all layers
        y = y - self.learnable_bias

        ############################################################
        # 2. pass through the rescaling layer in inverse direction
        y, ldj = self.rescaling_layer.inverse(y)
        log_det_J += ldj
        ############################################################

        # 1. pass through all affine coupling layers in inverse direction
        for layer in reversed(self.layers):
            y, ldj = layer.inverse(y)
            log_det_J += ldj

        with torch.no_grad():
            y = self.autoencoder.decoder(y)

        return y, log_det_J
