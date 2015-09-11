**pyvec** is a Python library that tries to solve one of the most important issues in effective deep learning, getting data into a format of which a neural network can understand - vectors. Vectorisation is the first obstacle that data scientists will have to resolve in order to begin training their algorithms on data.

## Installation

Installation is a fairly simple process that will only require a few minutes of your time.

First of all, you need to either [download the latest release](https://github.com/KeironO/Pyvec/archive/master.zip), or clone the repository. (```git clone https://www.github.com/KeironO/Pyvec```)

Then move/extract the files into whatever directory you want. Once you have done this, then just use ```imp``` to interface with the pyvec API.

```Python
import imp
pyvec_api = imp.load_source('api', 'path/to/pyvec/dir/pyvec/core/api.py')
```

And that's it!

I do hope to provide packages via ```pip``` eventually, but this will only happen once I have sufficiently completed the vectorisation of the three most important forms of raw data. (Text, Audio and Images)

## Usage

Working examples can be [found here](https://github.com/KeironO/pyvec/tree/master/examples).

#### Images

```Python
import imp

# Loading the API.
pyvec_api = imp.load_source('api', 'path/to/pyvec/dir/pyvec/core/api.py')

# The directory of which the images are found.
directory = "/path/to/image/dir/"


# Height and width of input. (The size of the input layer)
custom_height, custom_width = 128
'''
We would like to split the dataset into three datasets.

One for training (70%), one for validation (15%) and another one for testing (15%).

Split is a float that represents the percentage of training data we would like. So, for example 0.9 is equal to 90%.
''''
split = 0.7

'''
If we would like to return a test dataset, then we set this to True.

Setting it to False will only return training and validation datasets.

If you would just like the entire dataset, then you have to just use load_images in the API.
'''
with_test = True

# To return the vectorised data.

train_data, train_label, val_data, val_label, nb_classes, image_labels = pyvec_api.load_images_and_split(directory, custom_height, custom_width, split, with_test)
```
