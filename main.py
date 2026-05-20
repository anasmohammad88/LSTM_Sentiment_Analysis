import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data.dataset import IMDBDataset
from data.preprocessing import TextPreprocessor, clean_text
from data.tokenizer import Tokenizer
from data.vocabulary import Vocabulary
from sklearn.model_selection import train_test_split
from model.lstm_model import LSTMClassifier
from training.config import Config
from training.trainer import Trainer

def main():
    """
    Main training pipeline.
    """

    # 1. Load dataset
    df = pd.read_csv("data/IMDB Dataset.csv")
    text = df["review"].tolist()
    label = df["sentiment"].tolist()
    X_train, X_valid, y_train, y_valid = train_test_split(text, label, test_size=0.2, random_state=42)
    
    # 2. Initialize tokenizer
    tokenizer = Tokenizer()
    
    # 3. Build vocabulary
    vocab = Vocabulary(Config.VOCAB_SIZE, Config.MIN_FREQUENCY)
    vocab.build_vocabulary(X_train, tokenizer)
    
    
    sample = X_train[0]
    print("\nRAW:")
    print(sample[:300])

    cleaned = clean_text(sample)
    print("\nCLEANED:")
    print(cleaned[:300])

    tokens = tokenizer.tokenize(cleaned)
    print("\nTOKENS:")
    print(tokens[:20])

    encoded = vocab.encode(tokens)
    print("\nENCODED:")
    print(encoded[:20])

    decoded = vocab.decode(encoded)
    print("\nDECODED:")
    print(decoded[:20])
    print("\nVOCAB SIZE:")
    print(len(vocab))

    # 4. Create preprocessor
    preprocessor = TextPreprocessor(tokenizer, vocab)
    
    # 5. Create datasets
    train_data = IMDBDataset(X_train, y_train, preprocessor, Config.MAX_SEQUENCE_LENGTH)
    valid_data = IMDBDataset(X_valid, y_valid, preprocessor, Config.MAX_SEQUENCE_LENGTH)
    
    # 6. Create dataloaders
    train_loader = DataLoader(dataset=train_data, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=2)
    valid_loader = DataLoader(dataset=valid_data, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=2)
    
    # for text_batch, label_batch in train_loader:
    #     first_sample = text_batch[0]
    #     print(text_batch[0])

    #     break
    
    # 7. Initialize model
    model = LSTMClassifier(Config.VOCAB_SIZE, Config.EMBEDDING_DIM, Config.HIDDEN_DIM, Config.OUTPUT_DIM, Config.NUM_LAYERS, Config.DROPOUT)
    
    # 8. Initialize optimizer and loss
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(params=model.parameters(), lr=Config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=Config.PATIENCE)

    
    # 9. Initialize trainer
    trainer = Trainer(model, train_loader, valid_loader, optimizer, criterion, scheduler)
    
    # 10. Start training
    trainer.train(Config.EPOCHS)
    


if __name__ == "__main__":
    main()