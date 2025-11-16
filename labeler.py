"""
验证码图片标注工具
提供交互式界面用于标注验证码图片
"""

import os
import json
from pathlib import Path
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox
import shutil


class CaptchaLabeler:
    """验证码标注工具类"""
    
    def __init__(self, config):
        """
        初始化标注工具
        
        Args:
            config: 配置字典
        """
        self.input_dir = Path(config['input_dir'])
        self.output_dir = Path(config['output_dir'])
        self.labels_file = Path(config['labels_file'])
        self.image_format = config.get('image_format', 'png')
        self.char_set = config.get('char_set', '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载图片列表
        self.image_files = sorted([
            f for f in self.input_dir.iterdir() 
            if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
        ])
        
        # 加载已有标签
        self.labels = self.load_labels()
        
        # 当前索引
        self.current_index = 0
        
        # 初始化 GUI
        self.setup_gui()
        
    def load_labels(self):
        """加载已有标签"""
        labels = {}
        if self.labels_file.exists():
            try:
                with open(self.labels_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split('\t', 1)
                            if len(parts) == 2:
                                labels[parts[0]] = parts[1]
            except Exception as e:
                print(f"⚠️ 加载标签文件失败: {e}")
        return labels
    
    def save_labels(self):
        """保存标签到文件"""
        try:
            with open(self.labels_file, 'w', encoding='utf-8') as f:
                for filename, label in sorted(self.labels.items()):
                    f.write(f"{filename}\t{label}\n")
        except Exception as e:
            messagebox.showerror("错误", f"保存标签失败: {e}")
    
    def setup_gui(self):
        """设置 GUI 界面"""
        self.root = tk.Tk()
        self.root.title("验证码标注工具")
        self.root.geometry("800x600")
        
        # 图片显示区域
        self.image_frame = ttk.Frame(self.root)
        self.image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.image_label = ttk.Label(self.image_frame)
        self.image_label.pack(expand=True)
        
        # 输入区域
        input_frame = ttk.Frame(self.root)
        input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(input_frame, text="标签:").pack(side=tk.LEFT, padx=5)
        self.label_entry = ttk.Entry(input_frame, font=('Arial', 16), width=20)
        self.label_entry.pack(side=tk.LEFT, padx=5)
        self.label_entry.bind('<Return>', lambda e: self.save_current())
        self.label_entry.bind('<Key>', self.on_key_press)
        
        # 按钮区域
        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(button_frame, text="上一张 (←)", command=self.prev_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="保存 (Enter)", command=self.save_current).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="下一张 (→)", command=self.next_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="跳过", command=self.skip_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="删除", command=self.delete_image).pack(side=tk.LEFT, padx=5)
        
        # 状态栏
        self.status_label = ttk.Label(self.root, text="", relief=tk.SUNKEN)
        self.status_label.pack(fill=tk.X, side=tk.BOTTOM)
        
        # 加载第一张图片
        self.load_image()
        
    def on_key_press(self, event):
        """处理键盘输入"""
        char = event.char
        if char and char in self.char_set:
            # 自动聚焦到输入框并追加字符
            if self.root.focus_get() != self.label_entry:
                self.label_entry.focus_set()
                self.label_entry.insert(tk.END, char)
                return "break"
    
    def load_image(self):
        """加载当前图片"""
        if not self.image_files:
            messagebox.showinfo("提示", "没有找到图片文件")
            self.root.quit()
            return
        
        if self.current_index >= len(self.image_files):
            messagebox.showinfo("提示", "所有图片已标注完成!")
            self.save_labels()
            self.root.quit()
            return
        
        image_path = self.image_files[self.current_index]
        filename = image_path.name
        
        # 加载图片
        try:
            img = Image.open(image_path)
            # 调整大小以适应窗口
            img.thumbnail((600, 300), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo)
            self.image_label.image = photo  # 保持引用
            
            # 加载已有标签
            if filename in self.labels:
                self.label_entry.delete(0, tk.END)
                self.label_entry.insert(0, self.labels[filename])
            else:
                self.label_entry.delete(0, tk.END)
            
            # 更新状态
            self.status_label.config(
                text=f"进度: {self.current_index + 1}/{len(self.image_files)} | "
                     f"已标注: {len(self.labels)}/{len(self.image_files)} | "
                     f"文件: {filename}"
            )
            
            self.label_entry.focus_set()
            
        except Exception as e:
            messagebox.showerror("错误", f"加载图片失败: {e}")
            self.next_image()
    
    def save_current(self):
        """保存当前标注"""
        if not self.image_files or self.current_index >= len(self.image_files):
            return
        
        image_path = self.image_files[self.current_index]
        filename = image_path.name
        label = self.label_entry.get().strip()
        
        if not label:
            messagebox.showwarning("警告", "请输入标签")
            return
        
        # 验证标签字符
        if not all(c in self.char_set for c in label):
            invalid_chars = [c for c in label if c not in self.char_set]
            messagebox.showwarning(
                "警告", 
                f"标签包含无效字符: {''.join(invalid_chars)}\n"
                f"支持的字符: {self.char_set}"
            )
            return
        
        # 保存标签
        self.labels[filename] = label
        
        # 复制图片到输出目录
        output_path = self.output_dir / filename
        shutil.copy2(image_path, output_path)
        
        # 保存标签文件
        self.save_labels()
        
        # 移动到下一张
        self.next_image()
    
    def next_image(self):
        """下一张图片"""
        self.current_index += 1
        self.load_image()
    
    def prev_image(self):
        """上一张图片"""
        if self.current_index > 0:
            self.current_index -= 1
            self.load_image()
    
    def skip_image(self):
        """跳过当前图片"""
        self.next_image()
    
    def delete_image(self):
        """删除当前图片"""
        if not self.image_files or self.current_index >= len(self.image_files):
            return
        
        result = messagebox.askyesno("确认", "确定要删除这张图片吗?")
        if result:
            image_path = self.image_files[self.current_index]
            try:
                image_path.unlink()
                self.image_files.pop(self.current_index)
                if self.current_index >= len(self.image_files):
                    self.current_index = len(self.image_files) - 1
                self.load_image()
            except Exception as e:
                messagebox.showerror("错误", f"删除失败: {e}")
    
    def run(self):
        """运行标注工具"""
        self.root.mainloop()
        # 退出时保存
        self.save_labels()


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
    
    labeler_config = config.get('labeler', {})
    
    if not labeler_config.get('input_dir'):
        print("❌ 配置文件中必须包含 labeler.input_dir")
        return
    
    # 创建标注工具并运行
    labeler = CaptchaLabeler(labeler_config)
    labeler.run()


if __name__ == "__main__":
    main()

