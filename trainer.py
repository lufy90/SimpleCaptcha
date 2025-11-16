"""
CRNN 模型训练模块
用于训练或微调验证码识别模型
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
    """CRNN 模型架构"""
    
    def __init__(self, num_classes, image_height=64, image_width=128):
        """
        初始化 CRNN 模型
        
        Args:
            num_classes: 字符类别数（包括空白符）
            image_height: 图片高度
            image_width: 图片宽度
        """
        super(CRNN, self).__init__()
        
        # CNN 特征提取层
        self.cnn = nn.Sequential(
            # 第一层
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64x64
            
            # 第二层
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x32
            
            # 第三层
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x16
            
            # 第四层
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x8
            
            # 第五层
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 4x4
            
            # 第六层
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 2x2
        )
        
        # RNN 序列建模层
        self.rnn = nn.Sequential(
            nn.LSTM(512, 256, bidirectional=True, batch_first=True),
            nn.LSTM(512, 256, bidirectional=True, batch_first=True),
        )
        
        # 分类层
        self.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        """前向传播"""
        # CNN 特征提取
        conv = self.cnn(x)
        batch_size, channels, height, width = conv.size()
        
        # 重塑为序列格式 (batch, seq_len, features)
        conv = conv.permute(0, 3, 1, 2)  # (batch, width, channels, height)
        conv = conv.contiguous().view(batch_size, width, channels * height)
        
        # RNN 序列建模
        rnn_out, _ = self.rnn[0](conv)
        rnn_out, _ = self.rnn[1](rnn_out)
        
        # 分类
        output = self.fc(rnn_out)
        output = output.permute(1, 0, 2)  # (seq_len, batch, num_classes) for CTC
        
        return output


class CaptchaDataset(Dataset):
    """验证码数据集"""
    
    def __init__(self, data_dir, labels_file, char_set, transform=None, image_height=64, image_width=128):
        """
        初始化数据集
        
        Args:
            data_dir: 图片目录
            labels_file: 标签文件路径
            char_set: 字符集
            transform: 图像变换
            image_height: 图片高度
            image_width: 图片宽度
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.image_height = image_height
        self.image_width = image_width
        
        # 创建字符到索引的映射
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(char_set)}
        self.char_to_idx['<blank>'] = 0
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.num_classes = len(self.char_to_idx)
        
        # 加载标签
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
                                # 转换为索引序列
                                target = [self.char_to_idx.get(c, 0) for c in label]
                                self.samples.append((image_path, target, label))
        
        print(f"加载了 {len(self.samples)} 个样本")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        image_path, target, label = self.samples[idx]
        
        # 加载图片
        image = Image.open(image_path).convert('L')  # 转为灰度图
        
        # 调整大小
        image = image.resize((self.image_width, self.image_height), Image.Resampling.LANCZOS)
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)
        
        # 转换为张量
        target = torch.tensor(target, dtype=torch.long)
        
        return image, target, label


class CRNNTrainer:
    """CRNN 训练器"""
    
    def __init__(self, config):
        """
        初始化训练器
        
        Args:
            config: 配置字典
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
        
        # 创建目录
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 字符集
        char_set = config.get('char_set', '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
        self.char_set = char_set
        
        # 初始化模型
        self.model = None
        self.criterion = None
        self.optimizer = None
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
    
    def create_model(self, num_classes):
        """创建模型"""
        model = CRNN(
            num_classes=num_classes,
            image_height=self.image_height,
            image_width=self.image_width
        )
        
        if self.use_pretrained and self.pretrained_model:
            print(f"加载预训练模型: {self.pretrained_model}")
            checkpoint = torch.load(self.pretrained_model, map_location=self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        return model.to(self.device)
    
    def collate_fn(self, batch):
        """自定义批处理函数"""
        images = []
        targets = []
        labels = []
        input_lengths = []
        target_lengths = []
        
        # 计算经过6次MaxPool2d(2,2)后的序列长度
        # 每次池化宽度减半，6次后为 image_width / 2^6 = image_width / 64
        seq_length = self.image_width // 64
        
        for image, target, label in batch:
            images.append(image)
            targets.extend(target)
            labels.append(label)
            input_lengths.append(seq_length)  # 经过池化后的序列长度
            target_lengths.append(len(target))
        
        images = torch.stack(images)
        targets = torch.tensor(targets, dtype=torch.long)
        input_lengths = torch.tensor(input_lengths, dtype=torch.long)
        target_lengths = torch.tensor(target_lengths, dtype=torch.long)
        
        return images, targets, labels, input_lengths, target_lengths
    
    def train(self):
        """训练模型"""
        print("=" * 60)
        print("开始训练 CRNN 模型")
        print("=" * 60)
        print(f"设备: {self.device}")
        print(f"批次大小: {self.batch_size}")
        print(f"学习率: {self.learning_rate}")
        print(f"训练轮数: {self.num_epochs}")
        print("-" * 60)
        
        # 创建数据集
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
            print("❌ 数据集为空，无法训练")
            return
        
        # 划分训练集和验证集
        train_size = int(self.train_split * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        print(f"训练集: {train_size} 样本")
        print(f"验证集: {val_size} 样本")
        print(f"⚠️  警告: 数据集较小，建议至少1000+样本以获得更好的效果")
        if train_size < 100:
            print(f"⚠️  当前训练集只有 {train_size} 个样本，模型可能无法充分学习")
        
        # 创建数据加载器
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
        
        # 创建模型
        num_classes = full_dataset.num_classes
        self.model = self.create_model(num_classes)
        
        # 损失函数和优化器
        self.criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        
        # 训练循环
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            
            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs} [Train]")
            for images, targets, labels, input_lengths, target_lengths in train_pbar:
                images = images.to(self.device)
                targets = targets.to(self.device)
                input_lengths = input_lengths.to(self.device)
                target_lengths = target_lengths.to(self.device)
                
                # 前向传播
                self.optimizer.zero_grad()
                outputs = self.model(images)
                
                # 计算损失
                loss = self.criterion(outputs, targets, input_lengths, target_lengths)
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                train_pbar.set_postfix({'loss': loss.item()})
            
            avg_train_loss = train_loss / len(train_loader)
            self.train_losses.append(avg_train_loss)
            
            # 验证阶段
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
                    
                    # 计算准确率（简单解码）
                    batch_size = images.size(0)
                    for i in range(batch_size):
                        output_seq = outputs[:, i, :]  # (seq_len, num_classes)
                        pred_indices = output_seq.argmax(dim=1)
                        
                        # 简单CTC解码
                        decoded = []
                        prev_idx = None
                        for idx in pred_indices:
                            idx_item = idx.item()
                            if idx_item != 0 and idx_item != prev_idx:
                                decoded.append(idx_item)
                            prev_idx = idx_item
                        
                        # 获取真实标签
                        start_idx = sum(target_lengths[:i])
                        end_idx = start_idx + target_lengths[i]
                        true_label = targets[start_idx:end_idx].cpu().tolist()
                        
                        # 比较（简单比较，不考虑顺序）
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
            
            # 更新学习率
            scheduler.step()
            
            # 保存最佳模型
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
                print(f"\n✓ 保存最佳模型 (验证损失: {avg_val_loss:.4f})")
            
            # 保存检查点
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
        
        # 绘制训练曲线
        self.plot_training_curve()
        
        print("\n" + "=" * 60)
        print("训练完成!")
        print(f"最佳模型保存在: {self.model_dir / 'best_model.pth'}")
        print("=" * 60)
    
    def plot_training_curve(self):
        """绘制训练曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig(self.model_dir / 'training_curve.png')
        print(f"训练曲线已保存: {self.model_dir / 'training_curve.png'}")


def main():
    """主函数"""
    import yaml
    
    # 读取配置
    config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        print(f"❌ 配置文件不存在: {config_path}")
        return
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    trainer_config = config.get('trainer', {})
    
    if not trainer_config.get('data_dir') or not trainer_config.get('labels_file'):
        print("❌ 配置文件中必须包含 trainer.data_dir 和 trainer.labels_file")
        return
    
    # 从 labeler 配置获取字符集
    labeler_config = config.get('labeler', {})
    trainer_config['char_set'] = labeler_config.get('char_set', 
        '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
    
    # 创建训练器并训练
    trainer = CRNNTrainer(trainer_config)
    trainer.train()


if __name__ == "__main__":
    main()

