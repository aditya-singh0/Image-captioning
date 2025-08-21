import torch
import torch.nn as nn
import torchvision.models as models
from torch.nn.utils.rnn import pack_padded_sequence

class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super(EncoderCNN, self).__init__()
        # Use a pre-trained ResNet-50 model
        resnet = models.resnet50(pretrained=True)
        # Remove the last fully connected layer
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.linear = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)
        
    def forward(self, images):
        with torch.no_grad():
            features = self.resnet(images)
        features = features.reshape(features.size(0), -1)
        features = self.linear(features)
        features = self.bn(features)
        return features

class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(DecoderRNN, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)
        
    def forward(self, features, captions, lengths):
        embeddings = self.embed(captions)
        # Concatenate image features and caption embeddings
        embeddings = torch.cat((features.unsqueeze(1), embeddings), 1)
        # Pack the sequence to handle variable length sequences
        packed = pack_padded_sequence(embeddings, lengths, batch_first=True, enforce_sorted=False)
        hiddens, _ = self.lstm(packed)
        outputs = self.linear(hiddens[0])
        return outputs
    
    def sample(self, features, max_len=20):
        """Generate captions for given image features using greedy search."""
        states = None
        sampled_ids = []
        inputs = features.unsqueeze(1)
        
        for i in range(max_len):
            hiddens, states = self.lstm(inputs, states)  # hiddens: (batch_size, 1, hidden_size)
            outputs = self.linear(hiddens.squeeze(1))     # outputs:  (batch_size, vocab_size)
            _, predicted = outputs.max(1)                 # predicted: (batch_size)
            sampled_ids.append(predicted)
            inputs = self.embed(predicted)                # inputs: (batch_size, embed_size)
            inputs = inputs.unsqueeze(1)                  # inputs: (batch_size, 1, embed_size)
            
        sampled_ids = torch.stack(sampled_ids, 1)         # sampled_ids: (batch_size, max_seq_length)
        return sampled_ids

class ImageCaptioningModel(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(ImageCaptioningModel, self).__init__()
        self.encoder = EncoderCNN(embed_size)
        self.decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers)
        
    def forward(self, images, captions, lengths):
        features = self.encoder(images)
        outputs = self.decoder(features, captions, lengths)
        return outputs
    
    def caption_image(self, image, vocab, max_length=20):
        """Generate caption for a single image."""
        # Generate an caption from the image
        feature = self.encoder(image.unsqueeze(0))
        sampled_ids = self.decoder.sample(feature, max_length)
        
        # Convert word_ids to words
        sampled_ids = sampled_ids[0].cpu().numpy()
        
        # Convert word_ids to words
        sampled_caption = []
        for word_id in sampled_ids:
            word = vocab.itos[word_id]
            if word == '<EOS>':
                break
            if word not in ['<SOS>', '<PAD>', '<UNK>']:
                sampled_caption.append(word)
                
        sentence = ' '.join(sampled_caption)
        return sentence
