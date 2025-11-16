"""
验证码数据爬取与训练系统
主入口文件，提供统一的命令行接口
"""

import argparse
import sys
from pathlib import Path
import yaml


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='验证码数据爬取与训练系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 爬取验证码图片
  python main.py crawl
  
  # 标注验证码图片
  python main.py label
  
  # 训练 CRNN 模型
  python main.py train
        """
    )
    
    parser.add_argument(
        'command',
        choices=['crawl', 'label', 'train'],
        help='要执行的命令: crawl (爬取), label (标注), train (训练)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='配置文件路径 (默认: config.yaml)'
    )
    
    args = parser.parse_args()
    
    # 检查配置文件
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ 配置文件不存在: {config_path}")
        sys.exit(1)
    
    # 读取配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 根据命令执行相应功能
    if args.command == 'crawl':
        print("启动爬虫模块...")
        from crawler import CaptchaCrawler
        import asyncio
        
        crawler_config = config.get('crawler', {})
        if not crawler_config.get('url') or not crawler_config.get('captcha_selector'):
            print("❌ 配置文件中必须包含 crawler.url 和 crawler.captcha_selector")
            sys.exit(1)
        
        crawler = CaptchaCrawler(crawler_config)
        asyncio.run(crawler.crawl())
    
    elif args.command == 'label':
        print("启动标注工具...")
        from labeler import CaptchaLabeler
        
        labeler_config = config.get('labeler', {})
        if not labeler_config.get('input_dir'):
            print("❌ 配置文件中必须包含 labeler.input_dir")
            sys.exit(1)
        
        labeler = CaptchaLabeler(labeler_config)
        labeler.run()
    
    elif args.command == 'train':
        print("启动训练模块...")
        from trainer import CRNNTrainer
        
        trainer_config = config.get('trainer', {})
        if not trainer_config.get('data_dir') or not trainer_config.get('labels_file'):
            print("❌ 配置文件中必须包含 trainer.data_dir 和 trainer.labels_file")
            sys.exit(1)
        
        # 从 labeler 配置获取字符集
        labeler_config = config.get('labeler', {})
        trainer_config['char_set'] = labeler_config.get('char_set', 
            '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
        
        trainer = CRNNTrainer(trainer_config)
        trainer.train()


if __name__ == "__main__":
    main()

