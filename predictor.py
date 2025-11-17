"""
Captcha Recognition Prediction Module
Use trained CRNN model for captcha recognition
"""

import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from torchvision import transforms
import argparse
import torch.nn.functional as F


class CRNN(nn.Module):
    """CRNN Model Architecture (consistent with definition in trainer.py)"""
    
    def __init__(self, num_classes, image_height=64, image_width=128):
        super(CRNN, self).__init__()
        
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        self.rnn = nn.Sequential(
            nn.LSTM(512, 256, bidirectional=True, batch_first=True),
            nn.LSTM(512, 256, bidirectional=True, batch_first=True),
        )
        
        self.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        conv = self.cnn(x)
        batch_size, channels, height, width = conv.size()
        conv = conv.permute(0, 3, 1, 2)
        conv = conv.contiguous().view(batch_size, width, channels * height)
        rnn_out, _ = self.rnn[0](conv)
        rnn_out, _ = self.rnn[1](rnn_out)
        output = self.fc(rnn_out)
        output = output.permute(1, 0, 2)
        return output


class CaptchaPredictor:
    """Captcha Predictor"""
    
    def __init__(self, model_path, char_set=None, image_height=64, image_width=128, device='cuda'):
        """
        Initialize predictor
        
        Args:
            model_path: Model file path
            char_set: Character set (if None, read from checkpoint)
            image_height: Image height
            image_width: Image width
            device: Device type
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_height = image_height
        self.image_width = image_width
        
        # Load checkpoint to get configuration
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint.get('config', {})
        
        # Get character set from checkpoint (prioritize checkpoint's character set)
        # Support two configuration structures: nested (config['trainer']['char_set']) and flat (config['char_set'])
        trainer_config = config.get('trainer', {})
        labeler_config = config.get('labeler', {})
        
        # Prioritize character set from checkpoint
        if 'char_set' in trainer_config:
            self.char_set = trainer_config['char_set']
        elif 'char_set' in labeler_config:
            self.char_set = labeler_config['char_set']
        elif 'char_set' in config:
            # Flat structure
            self.char_set = config['char_set']
        elif char_set is not None:
            self.char_set = char_set
        else:
            # Default character set
            self.char_set = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
        
        # Update image dimensions (if in checkpoint)
        # Support both nested and flat structures
        if 'image_height' in trainer_config:
            self.image_height = trainer_config['image_height']
        elif 'image_height' in config:
            self.image_height = config['image_height']
        
        if 'image_width' in trainer_config:
            self.image_width = trainer_config['image_width']
        elif 'image_width' in config:
            self.image_width = config['image_width']
        
        # Create character mapping
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.char_set)}
        self.char_to_idx['<blank>'] = 0
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.num_classes = len(self.char_to_idx)
        
        # Load model
        self.model = self.load_model(model_path, checkpoint)
        
        # Image transform
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    def load_model(self, model_path, checkpoint=None):
        """Load model"""
        if checkpoint is None:
            checkpoint = torch.load(model_path, map_location=self.device)
        
        # Create model (using num_classes calculated from character set read from checkpoint)
        model = CRNN(self.num_classes, self.image_height, self.image_width)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def decode(self, output):
        """
        CTC decoding
        
        Args:
            output: Model output (seq_len, num_classes) or (seq_len, batch, num_classes)
            
        Returns:
            str: Decoded string
        """
        # Handle different input shapes
        if output.dim() == 3:
            # (seq_len, batch, num_classes) -> (seq_len, num_classes)
            output = output.squeeze(1)
        elif output.dim() == 2:
            # (seq_len, num_classes) already correct shape
            pass
        else:
            raise ValueError(f"Unexpected output shape: {output.shape}")
        
        # Apply log_softmax (CTC typically uses log probabilities)
        log_probs = F.log_softmax(output, dim=1)  # (seq_len, num_classes)
        
        # Use greedy decoding: get most likely character at each time step
        output_indices = log_probs.argmax(dim=1)  # (seq_len,)
        
        # CTC decoding: remove duplicates and blanks
        # Standard CTC decoding logic:
        # 1. Remove consecutive duplicate characters (but allow non-consecutive duplicates)
        # 2. Remove blank tokens (index 0)
        decoded = []
        prev_idx = None
        
        for idx in output_indices:
            idx_item = idx.item()
            # If current character is not blank
            if idx_item != 0:  # 0 is blank
                # Only add if different from previous character (handle consecutive duplicates)
                if idx_item != prev_idx:
                    decoded.append(self.idx_to_char[idx_item])
            prev_idx = idx_item
        
        result = ''.join(decoded)
        
        # Count non-blank characters in the sequence
        non_blank_count = sum(1 for idx in output_indices if idx.item() != 0)
        
        # If decoded result is shorter than non-blank count, it means consecutive duplicates were merged
        # In this case, use lenient decoding strategy that preserves all non-blank characters
        # This ensures we get the expected number of digits (e.g., 4 digits for a 4-digit captcha)
        if non_blank_count > 0 and len(result) < non_blank_count:
            # Lenient strategy: use all non-blank characters (don't merge consecutive duplicates)
            decoded_alt = []
            for idx in output_indices:
                idx_item = idx.item()
                if idx_item != 0:
                    decoded_alt.append(self.idx_to_char[idx_item])
            result_alt = ''.join(decoded_alt)
            
            # Use lenient result if it's longer (preserves more information)
            if len(result_alt) > len(result):
                result = result_alt
        # Also handle edge case where result is empty or very short
        elif len(result) < 2:
            # Fallback strategy: use all non-blank characters
            decoded_alt = []
            for idx in output_indices:
                idx_item = idx.item()
                if idx_item != 0:
                    decoded_alt.append(self.idx_to_char[idx_item])
            result_alt = ''.join(decoded_alt)
            
            if len(result_alt) > len(result):
                result = result_alt
        
        return result
    
    def predict(self, image_path):
        """
        Predict single image
        
        Args:
            image_path: Image path
            
        Returns:
            str: Prediction result
        """
        # Load image
        image = Image.open(image_path).convert('L')
        image = image.resize((self.image_width, self.image_height), Image.Resampling.LANCZOS)
        
        # Convert to tensor
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(image_tensor)  # (seq_len, batch, num_classes)
            # Extract entire sequence for first batch
            result = self.decode(output)
            
            # Debug info: print original output shape and predicted character indices
            if output.dim() == 3:
                output_seq = output.squeeze(1)  # (seq_len, num_classes)
            else:
                output_seq = output
            pred_indices = output_seq.argmax(dim=1)
            print(f"Debug info: sequence length={output_seq.shape[0]}, predicted indices={pred_indices.tolist()}")
        
        return result
    
    def predict_batch(self, image_paths):
        """
        Batch prediction
        
        Args:
            image_paths: List of image paths
            
        Returns:
            list: List of prediction results
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                results.append(result)
            except Exception as e:
                print(f"Prediction failed {image_path}: {e}")
                results.append("")
        return results


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Captcha recognition prediction')
    parser.add_argument('--model', type=str, required=True, help='Model file path')
    parser.add_argument('--image', type=str, required=True, help='Image path')
    parser.add_argument('--char-set', type=str, default=None,
                       help='Character set (if not specified, will be read from model checkpoint)')
    parser.add_argument('--device', type=str, default='cuda', help='Device type')
    
    args = parser.parse_args()
    
    # Create predictor (char_set=None will automatically read from checkpoint)
    predictor = CaptchaPredictor(
        model_path=args.model,
        char_set=args.char_set,
        device=args.device
    )
    
    # Predict
    result = predictor.predict(args.image)
    print(f"Prediction result: {result}")


if __name__ == "__main__":
    main()

