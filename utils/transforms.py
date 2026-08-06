from collections.abc import Mapping
from torchvision import transforms
from typing import Tuple, Optional, Union


def _normalize_resize_size(image_size: Union[int, Tuple[int, int], Mapping]) -> Tuple[int, int]:
    """Return a valid (height, width) pair for torchvision Resize."""
    if hasattr(image_size, "to_dict"):
        image_size = image_size.to_dict()
    elif hasattr(image_size, "items") and not isinstance(image_size, Mapping):
        image_size = dict(image_size.items())
    elif hasattr(image_size, "keys") and hasattr(image_size, "__getitem__"):
        try:
            image_size = {key: image_size[key] for key in image_size.keys()}
        except Exception:
            pass

    if isinstance(image_size, Mapping):
        if 'height' in image_size and 'width' in image_size:
            return int(image_size['height']), int(image_size['width'])
        if 'shortest_edge' in image_size:
            size = int(image_size['shortest_edge'])
            return size, size
        if 'shortest_side' in image_size:
            size = int(image_size['shortest_side'])
            return size, size
        if 'size' in image_size:
            size = int(image_size['size'])
            return size, size
        raise ValueError(f"Unsupported image_size mapping: {image_size}")
    if isinstance(image_size, tuple):
        if len(image_size) != 2:
            raise ValueError(f"Expected image_size tuple of length 2, got {image_size}")
        return int(image_size[0]), int(image_size[1])
    if hasattr(image_size, "height") and hasattr(image_size, "width"):
        return int(image_size.height), int(image_size.width)
    return int(image_size), int(image_size)


def get_efficientnet_transforms(image_size: int = 224, train: bool = True, random_erasing_p: float = 0.0,
                                geo_aug: bool = True):
    """Returns transforms for EfficientNet preprocessing.

    Uses ImageNet normalization (mean/std) and common augmentations for training.
    When geo_aug is False, the geometric/photometric train augmentations (random 360-degree
    rotation, horizontal/vertical flip, colour jitter) are dropped, leaving only resize and
    normalize. This supports the augmentation-isolation ablation that separates the rotation
    robustness contributed by the STN from that contributed by rotation augmentation.
    """
    resize_size = _normalize_resize_size(image_size)
    if train:
        tfs = [transforms.Resize(resize_size)]
        if geo_aug:
            tfs += [
                transforms.RandomRotation(degrees=(0, 360)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            ]
        tfs += [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        if random_erasing_p > 0.0:
            tfs.append(transforms.RandomErasing(p=random_erasing_p, scale=(0.02, 0.15), ratio=(0.3, 3.3)))
        return transforms.Compose(tfs)
    else:
        return transforms.Compose([
            transforms.Resize(resize_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])


def get_vit_transforms(image_size: Union[int, Tuple[int, int]] = 224, mean: Optional[Tuple[float, float, float]] = None,
                       std: Optional[Tuple[float, float, float]] = None, train: bool = True,
                       random_erasing_p: float = 0.0, geo_aug: bool = True):
    """Returns transforms for ViT preprocessing.

    By default ViT models often expect normalization near [0.5,0.5,0.5]/[0.5,0.5,0.5],
    but caller can supply `mean` and `std` (e.g., from `AutoImageProcessor`).
    When geo_aug is False, the geometric/photometric train augmentations are dropped
    (see get_efficientnet_transforms) for the augmentation-isolation ablation.
    """
    # sensible defaults if none provided
    if mean is None:
        mean = (0.5, 0.5, 0.5)
    if std is None:
        std = (0.5, 0.5, 0.5)

    resize_size = _normalize_resize_size(image_size)
    if train:
        tfs = [transforms.Resize(resize_size)]
        if geo_aug:
            tfs += [
                transforms.RandomRotation(degrees=(0, 360)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            ]
        tfs += [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
        if random_erasing_p > 0.0:
            tfs.append(transforms.RandomErasing(p=random_erasing_p, scale=(0.02, 0.15), ratio=(0.3, 3.3)))
        return transforms.Compose(tfs)
    else:
        return transforms.Compose([
            transforms.Resize(resize_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


def get_dual_transforms(eff_size: int = 224, vit_size: int = 224, vit_mean=None, vit_std=None, train: bool = True,
                        random_erasing_p: float = 0.0):
    return (
        get_efficientnet_transforms(eff_size, train, random_erasing_p=random_erasing_p),
        get_vit_transforms(vit_size, vit_mean, vit_std, train, random_erasing_p=random_erasing_p),
    )
