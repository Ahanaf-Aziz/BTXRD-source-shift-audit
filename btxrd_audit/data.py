"""The image dataset. Kept in its own file so data-loader workers can import it on any system."""
import torch
import torchvision.transforms as T
from PIL import Image
import config as C
from common import cache_path

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class XrayDataset(torch.utils.data.Dataset):
    def __init__(self, ids, labels, train):
        self.ids, self.labels = ids, labels
        if train:
            self.tf = T.Compose([
                T.RandomAffine(degrees=10, translate=(0.03, 0.03), scale=(0.9, 1.1)),
                T.RandomCrop(C.IMG_SIZE),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.ToTensor(), T.Normalize(MEAN, STD),
            ])
        else:
            self.tf = T.Compose([T.CenterCrop(C.IMG_SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(cache_path(self.ids[i])).convert("RGB")
        return self.tf(img), int(self.labels[i]), i
