# RealNVP CelebA

An experimental project on image generation with RealNVP on the CelebA dataset.

This project implements the full pipeline using PyTorch, including:

- **model design** – `real_nvp/networks.py`, `real_nvp/autoencoder.py` 
- **training** – `real_nvp/training.py`
- **evaluation** – `real_nvp/evaluation.py`
- **sampling** – `real_nvp/sampling.py`
- **interpolation** – `real_nvp/interpolation.py`
- **dataset preparation** – `real_nvp/datasets.py`

A key architectural idea of this project is to combine RealNVP with a pretrained autoencoder:

<p align="center">
  <img src="assets/autoencoder_in_realnvp.png" alt="Autoencoder in RealNVP" width="800">
</p>

To keep the training of RealNVP model computationally manageable, the model operates on a compact `3×32×32` representation.  
The pretrained autoencoder provides the connection to higher-resolution image space: 
the encoder maps an input image from `3×128×128` to `3×32×32`, RealNVP models this compressed representation, 
and the decoder maps the result back to image space.

The Jupyter notebooks form the workflow of this project:

- **autoencoder pretraining** – `notebooks/compress.ipynb`
- **RealNVP training with a pretrained autoencoder on CelebA** – `notebooks/train_celeba.ipynb`
- **latent-space interpolation and video generation** – `notebooks/interpolate_celeba.ipynb`