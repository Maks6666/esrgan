import os.path

from PIL import Image
import torch
from torchvision import transforms
from typing import Tuple
from models import generator, original_generator
import time
import cv2

class SuperResolution:
    def __init__(self, device, link, model, height, width):
        self.device = device
        self.link = link
        self.model = model
        self.height = height
        self.width = width

        self.transformer = transforms.Compose([transforms.Resize((64, 64)),
                                               transforms.ToTensor()])
        self.hr_images = "/Users/maxkucher/esrgan/hr_images"

    def preprocess_image(self) -> Tuple[torch.Tensor, float, float]:

        img = Image.open(self.link)
        h, w = img.size
        img = self.transformer(img)

        return img.to(self.device), h, w

    def prediction(self, img, h, w) -> float:
        start_time = time.time()
        pred = self.model.predict(img)
        fin_time = time.time()
        pred = cv2.resize(pred, (self.height, self.width))
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)

        name = os.path.basename(self.link)

        path = os.path.join(self.hr_images, f"resized_{name}")
        cv2.imwrite(path, pred)

        res_time = fin_time - start_time

        return res_time


    def __call__(self):
        img, h, w = self.preprocess_image()
        time = self.prediction(img, h, w)
        print(f"Done. Took {time:.3f} seconds.")


device = "mps" if torch.backends.mps.is_available() else "cpu"
link = "lr_images/5.jpg"
model = generator
height = 512
width = 512
#
# sr = SuperResolution(device, link, model, height, width)
# sr()





