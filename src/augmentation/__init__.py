# Data Augmentation Module using GAN
from .gan_model import TrafficGAN
from .augment import augment_traffic_data

__all__ = ["TrafficGAN", "augment_traffic_data"]
