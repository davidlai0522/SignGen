import torch
import torchvision.transforms as transforms
from .sign_language import SignLanguage


def get_dataset(data_path, config, video_frames_pred=None, start_at=0):
    """
    Get dataset for training/testing based on configuration.
    
    Args:
        data_path (str): Path to the dataset
        config: Configuration object containing dataset parameters
        video_frames_pred (int, optional): Number of frames to predict
        start_at (int): Starting index for dataset
        
    Returns:
        tuple: (train_dataset, test_dataset)
    """
    dataset_name = config.data.dataset.upper()
    
    if dataset_name == "SL" or dataset_name == "SIGNLANGUAGE":
        # Sign Language dataset
        num_frames = video_frames_pred if video_frames_pred is not None else config.data.num_frames
        
        # Training dataset
        train_dataset = SignLanguage(
            data_path=data_path,
            frames_per_sample=num_frames,
            train=True,
            random_time=True,
            random_horizontal_flip=getattr(config.data, 'random_flip', True),
            color_jitter=getattr(config.data, 'color_jitter', 0.0),
            image_size=config.data.image_size,
            total_videos=-1,
            skip_videos=start_at
        )
        
        # Test dataset
        test_dataset = SignLanguage(
            data_path=data_path,
            frames_per_sample=num_frames,
            train=False,
            random_time=False,
            random_horizontal_flip=False,
            color_jitter=0.0,
            image_size=config.data.image_size,
            total_videos=getattr(config.data, 'test_subset', -1),
            skip_videos=0
        )
        
    else:
        raise NotImplementedError(f"Dataset {dataset_name} not implemented")
    
    return train_dataset, test_dataset


def data_transform(config, X):
    """
    Transform data according to configuration.
    
    Args:
        config: Configuration object
        X: Input tensor
        
    Returns:
        torch.Tensor: Transformed tensor
    """
    if config.data.uniform_dequantization:
        X = X / 256.0 * 255.0 + torch.rand_like(X) / 256.0
    if config.data.gaussian_dequantization:
        X = X + torch.randn_like(X) * 0.01

    if config.data.rescaled:
        X = 2 * X - 1.0
    elif config.data.logit_transform:
        X = logit_transform(X)

    if hasattr(config, 'augmentation'):
        if config.augmentation.random_flip and not config.data.rescaled:
            X = random_flip_lr(X)
        elif config.augmentation.random_flip:
            X = random_flip_lr(X)

    return X


def inverse_data_transform(config, X):
    """
    Inverse transform data back to original format.
    
    Args:
        config: Configuration object
        X: Input tensor
        
    Returns:
        torch.Tensor: Inverse transformed tensor
    """
    if hasattr(config, 'augmentation'):
        if config.augmentation.random_flip:
            X = random_flip_lr(X, rev=True)

    if config.data.logit_transform:
        X = torch.sigmoid(X)
    elif config.data.rescaled:
        X = (X + 1.0) / 2.0

    return torch.clamp(X, 0.0, 1.0)


def logit_transform(image, lam=1e-6):
    """Apply logit transform to image."""
    image = lam + (1 - 2 * lam) * image
    return torch.log(image) - torch.log1p(-image)


def random_flip_lr(tensor, rev=False):
    """Randomly flip tensor left-right."""
    if not rev:
        if torch.rand(1) < 0.5:
            return torch.flip(tensor, dims=[-1])
    return tensor
