"""
验证码识别预测模块
使用训练好的 CRNN 模型进行验证码识别
"""

import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from torchvision import transforms
import argparse
import torch.nn.functional as F


class CRNN(nn.Module):
    """CRNN 模型架构（与 trainer.py 中的定义保持一致）"""
    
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
    """验证码预测器"""
    
    def __init__(self, model_path, char_set=None, image_height=64, image_width=128, device='cuda'):
        """
        初始化预测器
        
        Args:
            model_path: 模型文件路径
            char_set: 字符集（如果为None，则从检查点中读取）
            image_height: 图片高度
            image_width: 图片宽度
            device: 设备类型
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_height = image_height
        self.image_width = image_width
        
        # 加载检查点以获取配置
        checkpoint = torch.load(model_path, map_location=self.device)
        config = checkpoint.get('config', {})
        
        # 从检查点获取字符集（优先使用检查点中的字符集）
        # 支持两种配置结构：嵌套结构（config['trainer']['char_set']）和扁平结构（config['char_set']）
        trainer_config = config.get('trainer', {})
        labeler_config = config.get('labeler', {})
        
        # 优先使用检查点中的字符集
        if 'char_set' in trainer_config:
            self.char_set = trainer_config['char_set']
        elif 'char_set' in labeler_config:
            self.char_set = labeler_config['char_set']
        elif 'char_set' in config:
            # 扁平结构
            self.char_set = config['char_set']
        elif char_set is not None:
            self.char_set = char_set
        else:
            # 默认字符集
            self.char_set = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
        
        # 更新图像尺寸（如果检查点中有）
        # 支持嵌套和扁平两种结构
        if 'image_height' in trainer_config:
            self.image_height = trainer_config['image_height']
        elif 'image_height' in config:
            self.image_height = config['image_height']
        
        if 'image_width' in trainer_config:
            self.image_width = trainer_config['image_width']
        elif 'image_width' in config:
            self.image_width = config['image_width']
        
        # 创建字符映射
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.char_set)}
        self.char_to_idx['<blank>'] = 0
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.num_classes = len(self.char_to_idx)
        
        # 加载模型
        self.model = self.load_model(model_path, checkpoint)
        
        # 图像变换
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    def load_model(self, model_path, checkpoint=None):
        """加载模型"""
        if checkpoint is None:
            checkpoint = torch.load(model_path, map_location=self.device)
        
        # 创建模型（使用从检查点读取的字符集计算的num_classes）
        model = CRNN(self.num_classes, self.image_height, self.image_width)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def decode(self, output):
        """
        CTC 解码
        
        Args:
            output: 模型输出 (seq_len, num_classes) 或 (seq_len, batch, num_classes)
            
        Returns:
            str: 解码后的字符串
        """
        # 处理不同的输入形状
        if output.dim() == 3:
            # (seq_len, batch, num_classes) -> (seq_len, num_classes)
            output = output.squeeze(1)
        elif output.dim() == 2:
            # (seq_len, num_classes) 已经是正确形状
            pass
        else:
            raise ValueError(f"Unexpected output shape: {output.shape}")
        
        # 应用log_softmax（CTC通常使用log概率）
        log_probs = F.log_softmax(output, dim=1)  # (seq_len, num_classes)
        
        # 使用贪心解码：获取每个时间步最可能的字符
        output_indices = log_probs.argmax(dim=1)  # (seq_len,)
        
        # CTC解码：移除重复和空白符
        # 标准CTC解码逻辑：
        # 1. 移除连续的重复字符（但允许非连续的重复）
        # 2. 移除空白符（索引0）
        decoded = []
        prev_idx = None
        
        for idx in output_indices:
            idx_item = idx.item()
            # 如果当前字符不是空白符
            if idx_item != 0:  # 0是空白符
                # 只有当与前一个字符不同时才添加（处理连续重复）
                if idx_item != prev_idx:
                    decoded.append(self.idx_to_char[idx_item])
            prev_idx = idx_item
        
        result = ''.join(decoded)
        
        # 如果解码结果为空或太短，尝试更宽松的解码策略
        # 对于短序列，可能需要保留更多信息
        if len(result) < 2:
            # 备用策略：使用所有非空白字符（不合并重复）
            decoded_alt = []
            for idx in output_indices:
                idx_item = idx.item()
                if idx_item != 0:
                    decoded_alt.append(self.idx_to_char[idx_item])
            result_alt = ''.join(decoded_alt)
            
            # 如果备用策略结果更长，使用它
            if len(result_alt) > len(result):
                result = result_alt
        
        return result
    
    def predict(self, image_path):
        """
        预测单张图片
        
        Args:
            image_path: 图片路径
            
        Returns:
            str: 预测结果
        """
        # 加载图片
        image = Image.open(image_path).convert('L')
        image = image.resize((self.image_width, self.image_height), Image.Resampling.LANCZOS)
        
        # 转换为张量
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # 预测
        with torch.no_grad():
            output = self.model(image_tensor)  # (seq_len, batch, num_classes)
            # 提取第一个batch的整个序列
            result = self.decode(output)
            
            # 调试信息：打印原始输出形状和预测的字符索引
            if output.dim() == 3:
                output_seq = output.squeeze(1)  # (seq_len, num_classes)
            else:
                output_seq = output
            pred_indices = output_seq.argmax(dim=1)
            print(f"调试信息: 序列长度={output_seq.shape[0]}, 预测索引={pred_indices.tolist()}")
        
        return result
    
    def predict_batch(self, image_paths):
        """
        批量预测
        
        Args:
            image_paths: 图片路径列表
            
        Returns:
            list: 预测结果列表
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path)
                results.append(result)
            except Exception as e:
                print(f"预测失败 {image_path}: {e}")
                results.append("")
        return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='验证码识别预测')
    parser.add_argument('--model', type=str, required=True, help='模型文件路径')
    parser.add_argument('--image', type=str, required=True, help='图片路径')
    parser.add_argument('--char-set', type=str, default=None,
                       help='字符集（如果未指定，将从模型检查点中读取）')
    parser.add_argument('--device', type=str, default='cuda', help='设备类型')
    
    args = parser.parse_args()
    
    # 创建预测器（char_set为None时会自动从检查点读取）
    predictor = CaptchaPredictor(
        model_path=args.model,
        char_set=args.char_set,
        device=args.device
    )
    
    # 预测
    result = predictor.predict(args.image)
    print(f"预测结果: {result}")


if __name__ == "__main__":
    main()

