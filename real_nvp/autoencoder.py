import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms



class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()

        # compress from 3 x 128 x 128 to 3 x 32 x 32
        self.encoder = nn.Sequential(

            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),  # 16 x 128 x 128
            nn.BatchNorm2d(16),
            nn.ReLU(True),

            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # 32 x 64 x 64
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1),  # 32 x 32 x 32
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),  # 3 x 32 x 32
            nn.BatchNorm2d(3),
            nn.Tanh()   # output in range [-1,1], which corresponds to the input of the original model
        )

        # from 3 x 32 x 32 to 3 x 128 x 128
        self.decoder = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='bilinear'),  # 3 x 64 x 64

            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),  # 32 x 64 x 64
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            nn.Upsample(scale_factor=2, mode='bilinear'),  # 32 x 128 x 128

            nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),  # 16 x 128 x 128
            nn.BatchNorm2d(16),
            nn.ReLU(True),

            nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1),  # 3 x 128 x 128
            nn.BatchNorm2d(3),
            nn.Tanh()  # output in range [-1,1], which corresponds to the normalized dataset
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x









