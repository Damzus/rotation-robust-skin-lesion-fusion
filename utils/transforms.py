from collections.abc import Mapping
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF
from typing import Tuple, Optional, Union

# Corner fills a rotated test image commonly receives: black (PIL / pixel-space rotation),
# the ImageNet mean pixel (rotating an ImageNet-normalised tensor with zero padding) and mid
# grey (the same for a [0.5, 0.5, 0.5]-normalised ViT tensor).
_FIXED_FILLS = ((0, 0, 0), (124, 116, 104), (128, 128, 128))


class RandomRotationRandomFill:
    """Uniform rotation in [0, 360) whose exposed corners get a fill drawn per image.

    With probability 1/4 each, the fill is black, the ImageNet mean pixel, mid grey, or a
    uniformly random RGB colour. Training on all of them removes the single fixed fill that a
    model could otherwise learn as a cue (the corner-fill confound studied in the paper).
    Uses torch's RNG so DataLoader worker seeding applies.
    """

    def __call__(self, img):
        angle = float(torch.empty(1).uniform_(0.0, 360.0))
        k = int(torch.randint(0, 4, (1,)))
        fill = list(_FIXED_FILLS[k]) if k < 3 else [int(v) for v in torch.randint(0, 256, (3,))]
        return TF.rotate(img, angle, interpolation=transforms.InterpolationMode.NEAREST, fill=fill)

    def __repr__(self):
        return f"{self.__class__.__name__}(degrees=(0, 360), fill=random)"


def _rotation(rot_fill: str):
    if rot_fill == "black":
        return transforms.RandomRotation(degrees=(0, 360))
    if rot_fill == "random":
        return RandomRotationRandomFill()
    raise ValueError(f"unknown rot_fill {rot_fill!r} (expected 'black' or 'random')")


def get_shared_augmentation(image_size: Union[int, Tuple[int, int]] = 224, rot_fill: str = "black"):
    """PIL -> PIL geometric/photometric augmentation drawn ONCE per image and shared by both branches
    (train.py --shared-aug). Same operations and parameters as the per-branch training transforms;
    the branches then apply only their own resize/ToTensor/normalisation."""
    return transforms.Compose([
        transforms.Resize(_normalize_resize_size(image_size)),
        _rotation(rot_fill),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    ])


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
                                geo_aug: bool = True, rot_fill: str = "black"):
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
                _rotation(rot_fill),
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
                       random_erasing_p: float = 0.0, geo_aug: bool = True, rot_fill: str = "black"):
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
                _rotation(rot_fill),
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
