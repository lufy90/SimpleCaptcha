"""
Captcha Image Labeling Tool
Provides interactive interface for labeling captcha images
"""

import os
import json
from pathlib import Path
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox
import shutil


class CaptchaLabeler:
    """Captcha Labeling Tool Class"""
    
    def __init__(self, config):
        """
        Initialize labeling tool
        
        Args:
            config: Configuration dictionary
        """
        self.input_dir = Path(config['input_dir'])
        self.output_dir = Path(config['output_dir'])
        self.labels_file = Path(config['labels_file'])
        self.image_format = config.get('image_format', 'png')
        self.char_set = config.get('char_set', '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load image list
        self.image_files = sorted([
            f for f in self.input_dir.iterdir() 
            if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
        ])
        
        # Load existing labels
        self.labels = self.load_labels()
        
        # Current index
        self.current_index = 0
        
        # Initialize GUI
        self.setup_gui()
        
    def load_labels(self):
        """Load existing labels"""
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
                print(f"⚠️ Failed to load label file: {e}")
        return labels
    
    def save_labels(self):
        """Save labels to file"""
        try:
            with open(self.labels_file, 'w', encoding='utf-8') as f:
                for filename, label in sorted(self.labels.items()):
                    f.write(f"{filename}\t{label}\n")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save labels: {e}")
    
    def setup_gui(self):
        """Setup GUI interface"""
        self.root = tk.Tk()
        self.root.title("Captcha Labeling Tool")
        self.root.geometry("800x600")
        
        # Image display area
        self.image_frame = ttk.Frame(self.root)
        self.image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.image_label = ttk.Label(self.image_frame)
        self.image_label.pack(expand=True)
        
        # Input area
        input_frame = ttk.Frame(self.root)
        input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(input_frame, text="Label:").pack(side=tk.LEFT, padx=5)
        self.label_entry = ttk.Entry(input_frame, font=('Arial', 16), width=20)
        self.label_entry.pack(side=tk.LEFT, padx=5)
        self.label_entry.bind('<Return>', lambda e: self.save_current())
        self.label_entry.bind('<Key>', self.on_key_press)
        
        # Button area
        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(button_frame, text="Previous (←)", command=self.prev_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Save (Enter)", command=self.save_current).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Next (→)", command=self.next_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Skip", command=self.skip_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Delete", command=self.delete_image).pack(side=tk.LEFT, padx=5)
        
        # Status bar
        self.status_label = ttk.Label(self.root, text="", relief=tk.SUNKEN)
        self.status_label.pack(fill=tk.X, side=tk.BOTTOM)
        
        # Load first image
        self.load_image()
        
    def on_key_press(self, event):
        """Handle keyboard input"""
        char = event.char
        if char and char in self.char_set:
            # Auto focus to input box and append character
            if self.root.focus_get() != self.label_entry:
                self.label_entry.focus_set()
                self.label_entry.insert(tk.END, char)
                return "break"
    
    def load_image(self):
        """Load current image"""
        if not self.image_files:
            messagebox.showinfo("Info", "No image files found")
            self.root.quit()
            return
        
        if self.current_index >= len(self.image_files):
            messagebox.showinfo("Info", "All images have been labeled!")
            self.save_labels()
            self.root.quit()
            return
        
        image_path = self.image_files[self.current_index]
        filename = image_path.name
        
        # Load image
        try:
            img = Image.open(image_path)
            # Resize to fit window
            img.thumbnail((600, 300), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo)
            self.image_label.image = photo  # Keep reference
            
            # Load existing label
            if filename in self.labels:
                self.label_entry.delete(0, tk.END)
                self.label_entry.insert(0, self.labels[filename])
            else:
                self.label_entry.delete(0, tk.END)
            
            # Update status
            self.status_label.config(
                text=f"Progress: {self.current_index + 1}/{len(self.image_files)} | "
                     f"Labeled: {len(self.labels)}/{len(self.image_files)} | "
                     f"File: {filename}"
            )
            
            self.label_entry.focus_set()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {e}")
            self.next_image()
    
    def save_current(self):
        """Save current label"""
        if not self.image_files or self.current_index >= len(self.image_files):
            return
        
        image_path = self.image_files[self.current_index]
        filename = image_path.name
        label = self.label_entry.get().strip()
        
        if not label:
            messagebox.showwarning("Warning", "Please enter a label")
            return
        
        # Validate label characters
        if not all(c in self.char_set for c in label):
            invalid_chars = [c for c in label if c not in self.char_set]
            messagebox.showwarning(
                "Warning", 
                f"Label contains invalid characters: {''.join(invalid_chars)}\n"
                f"Supported characters: {self.char_set}"
            )
            return
        
        # Save label
        self.labels[filename] = label
        
        # Copy image to output directory
        output_path = self.output_dir / filename
        shutil.copy2(image_path, output_path)
        
        # Save label file
        self.save_labels()
        
        # Move to next
        self.next_image()
    
    def next_image(self):
        """Next image"""
        self.current_index += 1
        self.load_image()
    
    def prev_image(self):
        """Previous image"""
        if self.current_index > 0:
            self.current_index -= 1
            self.load_image()
    
    def skip_image(self):
        """Skip current image"""
        self.next_image()
    
    def delete_image(self):
        """Delete current image"""
        if not self.image_files or self.current_index >= len(self.image_files):
            return
        
        result = messagebox.askyesno("Confirm", "Are you sure you want to delete this image?")
        if result:
            image_path = self.image_files[self.current_index]
            try:
                image_path.unlink()
                self.image_files.pop(self.current_index)
                if self.current_index >= len(self.image_files):
                    self.current_index = len(self.image_files) - 1
                self.load_image()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete: {e}")
    
    def run(self):
        """Run labeling tool"""
        self.root.mainloop()
        # Save on exit
        self.save_labels()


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
    
    labeler_config = config.get('labeler', {})
    
    if not labeler_config.get('input_dir'):
        print("❌ Configuration file must contain labeler.input_dir")
        return
    
    # Create labeler and run
    labeler = CaptchaLabeler(labeler_config)
    labeler.run()


if __name__ == "__main__":
    main()

