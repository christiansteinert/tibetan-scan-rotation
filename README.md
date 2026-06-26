# Tibetan Scanned Document Orientation Classifier (based on ResNet-50)

A PoC PyTorch-based machine learning script to automatically detect whether scanned Tibetan documents are oriented correctly (right-side up) or reversed (upside down).

Scans are analyzed by taking chunks of each page and using a finetuned ResNet-50 Convolutional Neural Network (CNN) that classifies the orientation of each chunk. A majority vote across all chunks is then used to determine the overall orientation of the page.


## Prerequisites

Ensure you have Python 3.8+ installed. Install the required dependencies:
```bash
pip install torch torchvision pillow
```

## Usage

The script orientation_resnet.py provides a Command Line Interface (CLI) with two main modes: train and infer.

### Training the Model

To train the model, gather a collection of perfectly upright, clear Tibetan scanned pages and place them in a single directory.

```bash
python3 image-rotation.py train --data_dir /path/to/upright_pages/ --epochs 5 --batch_size 32 --lr 0.0001 --save_path resnet50_orientation.pth
```

Arguments:

* --data_dir: (Required) Path to the folder containing your upright training images (PNG/JPG).
* --epochs: Number of passes through the dataset (Default: 5).
* --batch_size: Number of tiles processed simultaneously. Lower this if you run out of GPU VRAM (Default: 32).
* --lr: Learning rate for the Adam optimizer (Default: 1e-4).
* --save_path: Filename to save the trained model weights (Default: resnet50_orientation.pth).

### Running Inference on a Document

To check the orientation of a new, high-resolution document scan:

```bash
python3 image-rotation.py infer --image_path /path/to/scanned_document.png --model_path resnet50_orientation.pth
```

Arguments:

* --image_path: (Required) Path to the document you want to classify.
* --model_path: Path to your trained model weights (Default: resnet50_orientation.pth).


How Inference Works:

1. The script trims the edges of the image so its dimensions are perfect multiples of 224.

2.  It slices the remaining image area into a grid of 224×224 tiles.

3. It passes these tiles through the FP16 ResNet-50 model in batches.

4. It outputs a percentage probability and a final judgment based on which orientation received the most "votes" from the tiles.


### Validating the model 

How to use the validation mode:

To run the validation mode, simply supply the folder containing correctly oriented test images.

```
python3 image-rotation.py validate --input_folder ./my_test_images
``

The script will loop over all the images, test them dynamically in both their upright and artificial upside-down states. It will create a result file called validation.csv in your working directory, and finally print the summarized accuracy statistics to your console.
