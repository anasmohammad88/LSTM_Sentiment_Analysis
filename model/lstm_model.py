import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, num_layers, dropout):
        super().__init__()

        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings= vocab_size, 
            embedding_dim=embedding_dim, 
            padding_idx= 0
        )
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Fully connected output layer
        self.fc = nn.Linear(in_features=hidden_dim, out_features=output_dim)
        

    def forward(self, input_ids):
        """
        Forward pass.
        """
        # Compute real sequence lengths, Ignore PAD tokens (0)
        lengths = (input_ids != 0).sum(dim=1).cpu()
        
        # Convert token indices -> embeddings
        embedded = self.embedding(input_ids)

        packed_embeddings = pack_padded_sequence(embedded, lengths=lengths, batch_first=True, enforce_sorted=False)
                
        # LSTM forward pass
        outputs, (hidden, cell) = self.lstm(packed_embeddings)

        # Get last hidden state, Apply dropout
        last_hidden = self.dropout(hidden[-1])

        # Classification layer
        logits = self.fc(last_hidden)

        return logits