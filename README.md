# Image Captioning with Deep Learning

This project implements an image captioning model using PyTorch, which can generate natural language descriptions of images. The model uses a CNN (ResNet-50) as an encoder and an LSTM as a decoder.

## Project Structure

- `model.py`: Contains the model architecture (EncoderCNN, DecoderRNN, ImageCaptioningModel)
- `dataset.py`: Handles data loading and preprocessing
- `config.py`: Configuration parameters for the model and training
- `train.py`: Script for training the model
- `requirements.txt`: Required Python packages

## Setup

1. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
pip install -r requirements.txt
```

2. Prepare your dataset:
   - Create a `data` directory
   - Place your images in the `data` directory
   - Create a `captions.txt` file with image-caption pairs (one per line, comma-separated)
   
Example `captions.txt`:
```
image1.jpg,a group of people playing soccer on a field
image2.jpg,a cat sitting on a windowsill
...
```

## Training

To train the model, run:
```bash
python train.py
```

Training parameters can be modified in `config.py`.

## Model Architecture

- **Encoder**: ResNet-50 (pre-trained on ImageNet) with a custom head
- **Decoder**: LSTM network for sequence generation
- **Training**: Teacher forcing with cross-entropy loss

## Customization

You can modify the following in `config.py`:
- Model dimensions (embed_size, hidden_size)
- Training parameters (batch_size, learning_rate, num_epochs)
- Data paths and preprocessing options

## Dependencies

- Python 3.7+
- PyTorch 1.9.0+
- torchvision
- NLTK
- Other dependencies listed in requirements.txt
