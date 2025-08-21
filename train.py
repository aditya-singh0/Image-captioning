import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torchvision import transforms
import os
from tqdm import tqdm
import numpy as np
import pandas as pd
from PIL import Image

from model import ImageCaptioningModel
from dataset import ImageCaptioningDataset, Vocabulary
from config import config

def collate_fn(data):
    """Create batch tensors from a list of tuples (image, caption, length)."""
    # Sort a data list by caption length (descending order)
    data.sort(key=lambda x: x[2], reverse=True)
    images, captions, lengths = zip(*data)
    
    # Merge images (from tuple of 3D tensor to 4D tensor)
    images = torch.stack(images, 0)
    
    # Merge captions (from tuple of 1D tensor to 2D tensor)
    targets = torch.zeros(len(captions), max(lengths)).long()
    for i, cap in enumerate(captions):
        end = lengths[i]
        targets[i, :end] = cap[:end]
        
    lengths = torch.tensor(lengths, dtype=torch.long)
    return images, targets, lengths

def train():
    # Device configuration
    device = config.device
    
    # Create model directory
    os.makedirs('models', exist_ok=True)
    
    # Image preprocessing, normalization for the pretrained resnet
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    
    # Load vocabulary wrapper
    vocab = Vocabulary(freq_threshold=config.vocab_threshold)
    
    # Build data loader
    train_dataset = ImageCaptioningDataset(
        config.dataset_path, 
        os.path.join(config.dataset_path, config.captions_file), 
        transform=transform
    )
    
    # Create data loader
    data_loader = DataLoader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn
    )
    
    # Build the models
    model = ImageCaptioningModel(
        embed_size=config.embed_size,
        hidden_size=config.hidden_size,
        vocab_size=len(vocab),
        num_layers=config.num_layers
    ).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config.learning_rate)
    
    # Train the models
    total_step = len(data_loader)
    for epoch in range(config.num_epochs):
        model.train()
        total_loss = 0
        
        for i, (images, captions, lengths) in enumerate(tqdm(data_loader)):
            # Set mini-batch dataset
            images = images.to(device)
            targets = captions.to(device)
            
            # Forward, backward and optimize
            outputs = model(images, targets, lengths)
            loss = criterion(outputs, targets.reshape(-1))
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Print log info
            if i % 10 == 0:
                print('Epoch [{}/{}], Step [{}/{}], Loss: {:.4f}'
                      .format(epoch+1, config.num_epochs, i, total_step, loss.item()))
        
        # Save the model checkpoints
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss,
                'vocab': vocab,
            }, f'models/model-{epoch+1}.ckpt')
            
        print(f'Epoch [{epoch+1}/{config.num_epochs}], Average Loss: {total_loss/total_step:.4f}')

if __name__ == '__main__':
    train()
