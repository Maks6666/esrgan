# Super-resolution GAN (ESRGAN)

![title.png](content/title.png)

This is a custom realisation of ESRGAN (Enhanced Super-Resolution Generative Adversarial Network) model, 
which was trained on DIV2K (https://www.kaggle.com/datasets/joe1995/div2k-dataset) dataset. This model is 
able to resize small-scaled images and restore their visual quality. Typically, when resizing images, their quality is lost, but this model has learned to correct low-quality images by increasing their resolution.
Model is combined with console interface, 
so everyone can test it and compare with original ESRGAN.

## Model 
ESRGAN as an usual GAN is made from two separate models - generator and discriminator. The most difficult part 
during my training process was to find correct discriminator, which is not too strong and too weak. In my 
architecture, I decided to use classificator-based discriminator with batch normalisation and LeakyReLU as main 
loss function. I also didn't use an activation function on the output layer, because loss function is 
based on nn.BCEWithLogitsLoss(), which doesn't require sigmoid. But here, the most interesting this is a generator.
Unlike ResNet-based one, here we use Residual-in-residual dense blocks, which are deeper and more stable for task 
of image super resolution. One of this blocks looks like that: 

```
class ResDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf+gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf+gc*2, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf+gc*3, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf+gc*4, nf, 3, 1, 1)

    def forward(self, x):
        out1 = self.lrelu(self.conv1(x))
        out2 = self.lrelu(self.conv2(torch.cat([x, out1], 1)))
        out3 = self.lrelu(self.conv3(torch.cat([x, out1, out2], 1)))
        out4 = self.lrelu(self.conv4(torch.cat([x, out1, out2, out3], 1)))
        out5 = self.lrelu(self.conv5(torch.cat([x, out1, out2, out3, out4], 1)))
        return x + out5 * 0.2

``` 

Then, I combined several of those blocks into a single one:

```
class RRDB(nn.Module):
    def __init__(self, nf, gc):
        super().__init__()

        self.block1 = ResDenseBlock(nf, gc)
        self.block2 = ResDenseBlock(nf, gc)
        self.block3 = ResDenseBlock(nf, gc)

    def forward(self, x):
        out = self.block1(x)
        out = self.block2(out)
        out = self.block3(out)

        return x + out * 0.2
``` 

And from such RRDB blocks, I built my generator architecture. In my case, I used 23 of them, to make a network deep enough.
I also used an upsampling in generator twice to increase size of an image. I used a F.interpolate(fea, scale_factor=2, mode="nearest")
as upsampler instead of torch.nn.Upsample to prevent blurring of images. So here, size of image is increasing in 4 times.

## Data preparation

The dataset I trained my model on only contained 800 images, which wasn't enough for a full training session. 
Therefore, I used an approach that involved extracting a random patch of a certain size from the image, 
applying transformations to it, and then artificially reducing its quality. To create a pair of images, one low-quality and the other high-quality, 
I used resize((width, height), Image.BICUBIC) for artificial blurring. 
Each time I call the pair of images, a new patch will be returned to diversify the training set.

```
class DIV2KDataset(Dataset):
    def __init__(self, image_path, patch_size=128, scale=4):
        super().__init__()

        # This will return patches, on which, models will be trained
        
        self.image_path = image_path
        self.image_list = sorted(os.listdir(self.image_path))
        
        self.hr_patch_size = patch_size
        self.lr_patch_size = patch_size // scale
        self.scale = scale

        
        self.common_transform = transforms.Compose([
            transforms.RandomCrop(patch_size), 
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10),
        ])
        
        self.to_tensor = transforms.ToTensor()


    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        path = os.path.join(self.image_path, self.image_list[idx])
        img = Image.open(path).convert("RGB")
        
        hr = self.common_transform(img)
        
        lr_width = hr.width // self.scale
        lr_height = hr.height // self.scale
        
        lr = hr.resize((lr_width, lr_height), Image.BICUBIC)
        
        hr_tensor = self.to_tensor(hr)
        lr_tensor = self.to_tensor(lr)
        
        return lr_tensor, hr_tensor
``` 

## Training
ESRGAN training is a fairly complex process requiring fine-tuning of parameters. Among other things, it is divided into two stages: 

- Independent training of the generator to calculate the L1 error and the PSNR metric - the pixel-by-pixel difference between the real image and the generated one.
The main goal of this stage is to minimize the L1 error and to increase the PSNR metric to sharpen the textures of the generated images, 
although details will be added later. At this stage, the generator's output doesn't need to be perfectly similar to the original. 
Instead, blurred images with a sufficiently high PSNR value (24-26) are a satisfactory result. For more details look on "pretrained" function in super-resolution.ipynb


- Joint training of the generator and discriminator as a fully-fledged GAN. It is at this stage that deeper and more distinct textures will be added to the image. 
This is achieved through a number of parameters. Firstly, during this training, 
the L1 loss between the generated images and the real ones is also calculated. 
Secondly, the adversarial loss is also calculated. However, also important is the calculation of perceptual error—the similarity between images calculated using a separate neural network (in my case, VGG-19). 
These errors are ultimately summed and multiplied by regularization values, 
which ensures stable training.
Some regularization values, such as lamda_adv (for adjusting the adversarial loss), will be increased during training to enhance the role of GAN in training.
For more details look on "train_gan" function in super-resolution.ipynb

## Loss functions 
However, the role of adversarial loss in ESRGAN is somewhat different than in conventional GAN.
The Relativistic average GAN approach (RA_GAN) is used as a function for calculating the adversarial loss in ESRGAN.
While in a classic GAN, the discriminator returns 0 and 1 as a "real/fake" classification, 
which quickly leads to the generator running out of useful gradients, 
RA_GAN reverses this and teaches the discriminator to return the difference, 
which is how much more real the generated image is than the average of the opposite class.

Here is idea of RaGan loss for discriminator:

![D.png](content/D.png)

Where, x_r - real images, x_f - fake ones, D(...) - logit of discriminator, 𝜎(...) - sigmoid to turn 
logits into probabilities and E - is a mean value for batch.

We could formally split this formula into two parts for better understanding: first part makes real images 
look more real that a mean fake value and a second part makes fake image look more fake than a mean real value. 
And here, how it is realised in code:

```
real_mean = torch.mean(real_map.detach())
fake_mean = torch.mean(fake_map.detach())
            
loss_real = self.criterion(real_map - fake_mean, torch.ones_like(real_map))
loss_fake = self.criterion(fake_map - real_mean, torch.zeros_like(fake_map))

``` 
So, the first part of the formula is just a loss_real, and the second one is a loss_fake.

And there is also a separate idea for generator loss: 

![G.png](content/G.png)

Where the idea is opposite - it tries to make fake image more real, than mean real and 
real image to look more fake, than average fake and here is how it is realised in code:

```
real_mean = torch.mean(real_map.detach())
fake_mean = torch.mean(fake_map)         
           
loss_real = self.criterion(real_map - fake_mean, torch.zeros_like(real_map))
loss_fake = self.criterion(fake_map - real_mean, torch.ones_like(fake_map))
``` 

For more details look at function GAN_loss in super-resolution.ipynb.

## Realisation
You can also test this model on your own images. 
To do this, place a small, low-quality image in the lr_images folder and run the main.py file. 
Enter your image index into the console, which will be displayed on the screen. 
Then, select the model you want to use for the task. You can use mine or the original ESRGAN.
Then enter the desired image size, after which it will be available in the hr_images folder.

Thanks for attention!
### Autors:
- Maks Kucher (maxim.kucher2005@gmail.com / Telegramm (for contacts): @aeternummm)







