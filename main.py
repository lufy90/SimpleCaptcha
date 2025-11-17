"""
Captcha Data Crawling and Training System
Main entry file providing unified command-line interface
"""

import argparse
import sys
from pathlib import Path
import yaml


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Captcha Data Crawling and Training System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Crawl captcha images
  python main.py crawl
  
  # Label captcha images
  python main.py label
  
  # Train CRNN model
  python main.py train
        """
    )
    
    parser.add_argument(
        'command',
        choices=['crawl', 'label', 'train'],
        help='Command to execute: crawl (crawl), label (label), train (train)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Configuration file path (default: config.yaml)'
    )
    
    args = parser.parse_args()
    
    # Check configuration file
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ Configuration file not found: {config_path}")
        sys.exit(1)
    
    # Read configuration
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Execute corresponding function based on command
    if args.command == 'crawl':
        print("Starting crawler module...")
        from crawler import CaptchaCrawler
        import asyncio
        
        crawler_config = config.get('crawler', {})
        if not crawler_config.get('url') or not crawler_config.get('captcha_selector'):
            print("❌ Configuration file must contain crawler.url and crawler.captcha_selector")
            sys.exit(1)
        
        crawler = CaptchaCrawler(crawler_config)
        asyncio.run(crawler.crawl())
    
    elif args.command == 'label':
        print("Starting labeling tool...")
        from labeler import CaptchaLabeler
        
        labeler_config = config.get('labeler', {})
        if not labeler_config.get('input_dir'):
            print("❌ Configuration file must contain labeler.input_dir")
            sys.exit(1)
        
        labeler = CaptchaLabeler(labeler_config)
        labeler.run()
    
    elif args.command == 'train':
        print("Starting training module...")
        from trainer import CRNNTrainer
        
        trainer_config = config.get('trainer', {})
        if not trainer_config.get('data_dir') or not trainer_config.get('labels_file'):
            print("❌ Configuration file must contain trainer.data_dir and trainer.labels_file")
            sys.exit(1)
        
        # Get character set from labeler configuration
        labeler_config = config.get('labeler', {})
        trainer_config['char_set'] = labeler_config.get('char_set', 
            '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
        
        trainer = CRNNTrainer(trainer_config)
        trainer.train()


if __name__ == "__main__":
    main()

