
import os
import glob
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MultiLabelBinarizer


class ChestXrayDataset(Dataset):

    def __init__(
        self,
        csv_file,
        image_dir,
        transform=None
    ):

        self.df = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

        self.classes = [
            "Atelectasis",
            "Cardiomegaly",
            "Effusion",
            "Infiltration",
            "Mass",
            "Nodule",
            "Pneumonia",
            "Pneumothorax",
            "Consolidation",
            "Edema",
            "Emphysema",
            "Fibrosis",
            "Pleural_Thickening",
            "Hernia"
        ]

        # Convert labels
        self.df["label_list"] = self.df[
            "Finding Labels"
        ].apply(
            lambda x: []
            if x == "No Finding"
            else x.split("|")
        )

        self.mlb = MultiLabelBinarizer(
            classes=self.classes
        )

        self.mlb.fit([self.classes])

        # Build image lookup table
        print("Building image index...")

        self.image_paths = {}

        for path in glob.glob(
            os.path.join(
                image_dir,
                "**",
                "*.png"
            ),
            recursive=True
        ):
            filename = os.path.basename(path)
            self.image_paths[filename] = path

        print(
            f"Found {len(self.image_paths)} images"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_name = row["Image Index"]

        image_path = self.image_paths[image_name]

        image = Image.open(
            image_path
        ).convert("RGB")

        labels = self.mlb.transform(
            [row["label_list"]]
        )[0]

        labels = torch.tensor(
            labels,
            dtype=torch.float32
        )

        if self.transform:
            image = self.transform(image)

        return image, labels
