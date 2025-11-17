"""
CRNN Model Training Module
For training or fine-tuning captcha recognition models
"""

import os
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt


class CRNN(nn.Module):
    """CRNN Model Architecture"""
    
    def __init__(self, num_classes, image_height=64, image_width=128):
        """
        Initialize CRNN model
        
        Args:
            num_classes: Number of character classes (including blank)
            image_height: Image height
            image_width: Image width
        """
        super(CRNN, self).__init__()
        
        # CNN feature extraction layers
        self.cnn = nn.Sequential(
            # Layer 1
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64x64
            
            # Layer 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x32
            
            # Layer 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x16
            
            # Layer 4
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x8
            
            # Layer 5
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 4x4
            
            # Layer 6
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 2x2
        )
        
        # RNN sequence modeling layers
        self.rnn = nn.Sequential(
            nn.LSTM(512, 256, bidirectional=True, batch_first=True),
            nn.LSTM(512, 256, bidirectional=True, batch_first=True),
        )
        
        # Classification layer
        self.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        """Forward propagation"""
        # CNN feature extraction
        conv = self.cnn(x)
        batch_size, channels, height, width = conv.size()
        
        # Reshape to sequence format (batch, seq_len, features)
        conv = conv.permute(0, 3, 1, 2)  # (batch, width, channels, height)
        conv = conv.contiguous().view(batch_size, width, channels * height)
        
        # RNN sequence modeling
        rnn_out, _ = self.rnn[0](conv)
        rnn_out, _ = self.rnn[1](rnn_out)
        
        # Classification
        output = self.fc(rnn_out)
        output = output.permute(1, 0, 2)  # (seq_len, batch, num_classes) for CTC
        
        return output


class CaptchaDataset(Dataset):
    """Captcha Dataset"""
    
    def __init__(self, data_dir, labels_file, char_set, transform=None, image_height=64, image_width=128):
        """
        Initialize dataset
        
        Args:
            data_dir: Image directory
            labels_file: Label file path
            char_set: Character set
            transform: Image transform
            image_height: Image height
            image_width: Image width
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.image_height = image_height
        self.image_width = image_width
        
        # Create character to index mapping
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(char_set)}
        self.char_to_idx['<blank>'] = 0
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.num_classes = len(self.char_to_idx)
        
        # Load labels
        self.samples = []
        if Path(labels_file).exists():
            with open(labels_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split('\t', 1)
                        if len(parts) == 2:
                            filename, label = parts
                            image_path = self.data_dir / filename
                            if image_path.exists():
                                # Convert to index sequence
                                target = [self.char_to_idx.get(c, 0) for c in label]
                                self.samples.append((image_path, target, label))
        
        print(f"Loaded {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        image_path, target, label = self.samples[idx]
        
        # Load image
        image = Image.open(image_path).convert('L')  # Convert to grayscale
        
        # Resize
        image = image.resize((self.image_width, self.image_height), Image.Resampling.LANCZOS)
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        # Convert to tensor
        target = torch.tensor(target, dtype=torch.long)
        
        return image, target, label


class CRNNTrainer:
    """CRNN Trainer"""
    
    def __init__(self, config):
        """
        Initialize trainer
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.data_dir = Path(config['data_dir'])
        self.labels_file = Path(config['labels_file'])
        self.model_dir = Path(config['model_dir'])
        self.checkpoint_dir = Path(config['checkpoint_dir'])
        self.batch_size = config.get('batch_size', 32)
        self.learning_rate = config.get('learning_rate', 0.001)
        self.num_epochs = config.get('num_epochs', 100)
        self.image_height = config.get('image_height', 64)
        self.image_width = config.get('image_width', 128)
        self.max_label_length = config.get('max_label_length', 6)
        self.train_split = config.get('train_split', 0.8)
        self.use_pretrained = config.get('use_pretrained', False)
        self.pretrained_model = config.get('pretrained_model')
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        
        # Create directories
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Character set
        char_set = config.get('char_set', '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
        self.char_set = char_set
        
        # Initialize model
        self.model = None
        self.criterion = None
        self.optimizer = None
        
        # Training history
        self.train_losses = []
        self.val_losses = []
    
    def create_model(self, num_classes):
        """Create model"""
        model = CRNN(
            num_classes=num_classes,
            image_height=self.image_height,
            image_width=self.image_width
        )
        
        if self.use_pretrained and self.pretrained_model:
            print(f"Loading pretrained model: {self.pretrained_model}")
            checkpoint = torch.load(self.pretrained_model, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        return model.to(self.device)
    
    def collate_fn(self, batch):
        """Custom batch processing function"""
        images = []
        targets = []
        labels = []
        input_lengths = []
        target_lengths = []
        
        # Calculate sequence length after 6 MaxPool2d(2,2) operations
        # Each pooling halves the width, after 6 times: image_width / 2^6 = image_width / 64
        seq_length = self.image_width // 64
        
        for image, target, label in batch:
            images.append(image)
            targets.extend(target)
            labels.append(label)
            input_lengths.append(seq_length)  # Sequence length after pooling
            target_lengths.append(len(target))
        
        images = torch.stack(images)
        targets = torch.tensor(targets, dtype=torch.long)
        input_lengths = torch.tensor(input_lengths, dtype=torch.long)
        target_lengths = torch.tensor(target_lengths, dtype=torch.long)
        
        return images, targets, labels, input_lengths, target_lengths
    
    def train(self):
        """Train model"""
        print("=" * 60)
        print("Starting CRNN model training")
        print("=" * 60)
        print(f"Device: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Number of epochs: {self.num_epochs}")
        print("-" * 60)
        
        # Create dataset
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        full_dataset = CaptchaDataset(
            self.data_dir,
            self.labels_file,
            self.char_set,
            transform=transform,
            image_height=self.image_height,
            image_width=self.image_width
        )
        
        if len(full_dataset) == 0:
            print("❌ Dataset is empty, cannot train")
            return
        
        # Split into training and validation sets
        train_size = int(self.train_split * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        print(f"Training set: {train_size} samples")
        print(f"Validation set: {val_size} samples")
        print(f"⚠️  Warning: Dataset is small, recommend at least 1000+ samples for better results")
        if train_size < 100:
            print(f"⚠️  Current training set has only {train_size} samples, model may not learn sufficiently")
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.collate_fn,
            num_workers=2
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.collate_fn,
            num_workers=2
        )
        
        # Create model
        num_classes = full_dataset.num_classes
        self.model = self.create_model(num_classes)
        
        # Loss function and optimizer
        self.criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        
        # Training loop
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs} [Train]")
            for images, targets, labels, input_lengths, target_lengths in train_pbar:
                images = images.to(self.device)
                targets = targets.to(self.device)
                input_lengths = input_lengths.to(self.device)
                target_lengths = target_lengths.to(self.device)
                
                # Forward propagation
                self.optimizer.zero_grad()
                outputs = self.model(images)
                
                # Calculate loss
                loss = self.criterion(outputs, targets, input_lengths, target_lengths)
                
                # Backward propagation
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                train_pbar.set_postfix({'loss': loss.item()})
            
            avg_train_loss = train_loss / len(train_loader)
            self.train_losses.append(avg_train_loss)
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{self.num_epochs} [Val]")
                for images, targets, labels, input_lengths, target_lengths in val_pbar:
                    images = images.to(self.device)
                    targets = targets.to(self.device)
                    input_lengths = input_lengths.to(self.device)
                    target_lengths = target_lengths.to(self.device)
                    
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets, input_lengths, target_lengths)
                    
                    val_loss += loss.item()
                    
                    # Calculate accuracy (simple decoding)
                    batch_size = images.size(0)
                    for i in range(batch_size):
                        output_seq = outputs[:, i, :]  # (seq_len, num_classes)
                        pred_indices = output_seq.argmax(dim=1)
                        
                        # Simple CTC decoding
                        decoded = []
                        prev_idx = None
                        for idx in pred_indices:
                            idx_item = idx.item()
                            if idx_item != 0 and idx_item != prev_idx:
                                decoded.append(idx_item)
                            prev_idx = idx_item
                        
                        # Get true label
                        start_idx = sum(target_lengths[:i])
                        end_idx = start_idx + target_lengths[i]
                        true_label = targets[start_idx:end_idx].cpu().tolist()
                        
                        # Compare (simple comparison, order-sensitive)
                        if decoded == true_label:
                            val_correct += 1
                        val_total += 1
                    
                    val_pbar.set_postfix({
                        'loss': loss.item(),
                        'acc': f'{val_correct/val_total*100:.1f}%' if val_total > 0 else '0%'
                    })
            
            avg_val_loss = val_loss / len(val_loader)
            val_accuracy = val_correct / val_total if val_total > 0 else 0.0
            self.val_losses.append(avg_val_loss)
            
            # Update learning rate
            scheduler.step()
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': avg_val_loss,
                    'config': self.config
                }
                torch.save(checkpoint, self.model_dir / 'best_model.pth')
                print(f"\n✓ Saved best model (validation loss: {avg_val_loss:.4f})")
            
            # Save checkpoint
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'config': self.config
            }
            torch.save(checkpoint, self.checkpoint_dir / f'checkpoint_epoch_{epoch+1}.pth')
            
            print(f"Epoch {epoch+1}/{self.num_epochs} - "
                  f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy*100:.2f}%")
        
        # Plot training curve
        self.plot_training_curve()
        
        print("\n" + "=" * 60)
        print("Training completed!")
        print(f"Best model saved at: {self.model_dir / 'best_model.pth'}")
        print("=" * 60)
    
    def plot_training_curve(self):
        """Plot training curve"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig(self.model_dir / 'training_curve.png')
        print(f"Training curve saved: {self.model_dir / 'training_curve.png'}")


def main():
    """Main function"""
    import yaml
    
    # Read configuration
    config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        print(f"❌ Configuration file not found: {config_path}")
        return
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    trainer_config = config.get('trainer', {})
    
    if not trainer_config.get('data_dir') or not trainer_config.get('labels_file'):
        print("❌ Configuration file must contain trainer.data_dir and trainer.labels_file")
        return
    
    # Get character set from labeler configuration
    labeler_config = config.get('labeler', {})
    trainer_config['char_set'] = labeler_config.get('char_set', 
        '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
    
    # Create trainer and train
    trainer = CRNNTrainer(trainer_config)
    trainer.train()


if __name__ == "__main__":
    main()

