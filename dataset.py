import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import nltk
from collections import Counter
import numpy as np

class Vocabulary:
    def __init__(self, freq_threshold):
        self.itos = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        self.stoi = {v: k for k, v in self.itos.items()}
        self.freq_threshold = freq_threshold
        
    def __len__(self):
        return len(self.itos)
    
    @staticmethod
    def tokenize(text):
        return nltk.tokenize.word_tokenize(text.lower())
    
    def build_vocabulary(self, sentence_list):
        frequencies = {}
        idx = 4
        
        for sentence in sentence_list:
            for word in self.tokenize(sentence):
                if word not in frequencies:
                    frequencies[word] = 1
                else:
                    frequencies[word] += 1
                
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1

class ImageCaptioningDataset(Dataset):
    def __init__(self, root_dir, captions_file, transform=None, freq_threshold=5):
        self.root_dir = root_dir
        self.df = pd.read_csv(captions_file)
        self.transform = transform
        
        # Initialize vocabulary and build vocab
        self.vocab = Vocabulary(freq_threshold)
        self.vocab.build_vocabulary(self.df['caption'].tolist())
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        caption = self.df.iloc[index]['caption']
        img_name = self.df.iloc[index]['image']
        
        # Load image
        img = Image.open(os.path.join(self.root_dir, img_name)).convert("RGB")
        
        if self.transform is not None:
            img = self.transform(img)
            
        # Convert caption to numerical values
        numerical_caption = [self.vocab.stoi["<SOS>"]]
        numerical_caption += [self.vocab.stoi.get(token, self.vocab.stoi["<UNK>"]) 
                            for token in self.vocab.tokenize(caption)]
        numerical_caption.append(self.vocab.stoi["<EOS>"])
        
        return img, torch.tensor(numerical_caption), len(numerical_caption)
