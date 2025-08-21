import torch

class Config:
    # Data
    dataset_path = "data"
    captions_file = "captions.txt"
    
    # Model parameters
    embed_size = 256
    hidden_size = 512
    num_layers = 1
    
    # Training parameters
    batch_size = 32
    num_epochs = 20
    learning_rate = 0.001
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Model saving
    model_path = 'model.pth'
    
    # Vocabulary
    vocab_threshold = 5  # Minimum word count threshold
    
    # Image preprocessing
    crop_size = 224
    
    # Beam search
    beam_size = 5
    
config = Config()
