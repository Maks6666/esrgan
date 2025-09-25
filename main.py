from menu import Menu
from sr import SuperResolution
from models import generator, original_generator
import torch




if __name__ == "__main__":
    lr = "lr_images"
    menu = Menu(lr)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    img_link, model_name, w, h = menu()

    model = None
    if model_name == "esrgan_custom":
        model = generator
    elif model_name == "esrgan_original":
        model = original_generator

    sr = SuperResolution(device, img_link, model, w, h)
    sr()



