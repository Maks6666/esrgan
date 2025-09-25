import os
from typing import Tuple
import os

class Menu:
    def __init__(self, lr_path) -> None:
        self.lr_path = lr_path
        self.models_list = ["esrgan_custom",  "esrgan_original"]

    def output_images(self) -> list:
        list = sorted(os.listdir(self.lr_path))
        for i, obj in enumerate(list):
            print(f"{i+1}: {obj}")

        return list
    def choose_image(self, list) -> str:
        while True:
            try:
                idx = int(input("Choose an available image: "))
            except ValueError:
                print("Please enter a number")
                continue

            if idx == 0:
                print("Please enter an available index")
                continue

            if idx <= len(list):
                return list[int(idx)-1]

    def output_models(self) -> None:
        for i, obj in enumerate(self.models_list):
            print(f"{i+1}: {obj}")

    def choose_model(self) -> str:
        while True:
            try:
                idx = int(input("Choose an available model: "))
            except ValueError:
                print("Please enter a number")
                continue

            if idx == 0:
                print("Please enter an available index")
                continue

            if idx <= len(self.models_list):
                return self.models_list[int(idx)-1]


    def set_params(self) -> Tuple[int, int]:
        w, h = None, None
        while True:
            try:
                w = int(input("Choose the width: "))
                h = int(input("Choose the height: "))

                return w, h

            except ValueError:
                print("Please enter a number")
                continue

    def __call__(self) -> Tuple[str, str, int, int]:
        list = self.output_images()
        img_num = self.choose_image(list)
        img_link = os.path.join(self.lr_path, img_num)
        self.output_models()
        model_name = self.choose_model()
        w, h = self.set_params()
        return img_link, model_name, w, h




# lr = "lr_images"
# menu = Menu(lr)
# print(menu())

