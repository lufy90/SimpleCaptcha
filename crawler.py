"""
Captcha Image Crawler Module
Use Playwright to crawl captcha images from specified URLs
"""

import asyncio
import os
import aiohttp
from datetime import datetime
from pathlib import Path
from playwright.async_api import async_playwright
from PIL import Image
import json


class CaptchaCrawler:
    """Captcha Crawler Class"""
    
    def __init__(self, config):
        """
        Initialize crawler
        
        Args:
            config: Configuration dictionary containing url, captcha_selector, output_dir, etc.
        """
        self.url = config['url']
        self.selector = config['captcha_selector']
        self.output_dir = Path(config['output_dir'])
        self.headless = config.get('headless', True)
        self.wait_time = config.get('wait_time', 2)
        self.max_images = config.get('max_images', 100)
        self.delay = config.get('delay', 1)
        self.viewport = config.get('viewport', {'width': 1280, 'height': 720})
        self.refresh_function = config.get('refresh_function')
        # Download method: 'screenshot' (screenshot), 'download' (download from URL), 'both' (both methods)
        self.download_method = config.get('download_method', 'screenshot')
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    async def download_image_from_url(self, image_url, filepath):
        """
        Download image from URL
        
        Args:
            image_url: Image URL
            filepath: Save path
            
        Returns:
            bool: Whether download succeeded
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(image_url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                    if response.status == 200:
                        content = await response.read()
                        with open(filepath, 'wb') as f:
                            f.write(content)
                        return True
                    else:
                        print(f"❌ Download failed, status code: {response.status}")
                        return False
        except Exception as e:
            print(f"❌ Failed to download image: {e}")
            return False
    
    async def save_captcha_image(self, page, index):
        """
        Save captcha image
        
        Args:
            page: Playwright page object
            index: Image index
            
        Returns:
            bool: Whether save succeeded
        """
        try:
            # Wait for element to appear
            await page.wait_for_selector(self.selector, timeout=10000)
            
            # Get element
            element = await page.query_selector(self.selector)
            if not element:
                print(f"❌ Selector not found: {self.selector}")
                return False
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            success = False
            
            # Choose download method based on configuration
            if self.download_method in ('download', 'both'):
                # Try to get image URL from src attribute
                try:
                    image_url = await element.get_attribute('src')
                    if image_url:
                        # Handle relative URL
                        if image_url.startswith('//'):
                            image_url = 'https:' + image_url
                        elif image_url.startswith('/'):
                            # Build full URL from current page URL
                            page_url = page.url
                            base_url = '/'.join(page_url.split('/')[:3])
                            image_url = base_url + image_url
                        elif not image_url.startswith('http'):
                            # Relative path
                            page_url = page.url
                            base_url = '/'.join(page_url.split('/')[:-1]) + '/'
                            image_url = base_url + image_url
                        
                        filename = f"captcha_{index:04d}_{timestamp}.png"
                        filepath = self.output_dir / filename
                        
                        if await self.download_image_from_url(image_url, filepath):
                            print(f"✓ [{index}/{self.max_images}] Downloaded: {filename} (URL: {image_url[:50]}...)")
                            success = True
                        else:
                            print(f"⚠️ [{index}/{self.max_images}] Download failed, trying screenshot method...")
                    else:
                        print(f"⚠️ [{index}/{self.max_images}] Element has no src attribute, using screenshot method...")
                except Exception as e:
                    print(f"⚠️ [{index}/{self.max_images}] Failed to get image URL: {e}, trying screenshot method...")
            
            # If download method failed or configured for screenshot, use screenshot method
            if not success and self.download_method in ('screenshot', 'both'):
                filename = f"captcha_{index:04d}_{timestamp}.png"
                filepath = self.output_dir / filename
                
                await element.screenshot(path=str(filepath))
                print(f"✓ [{index}/{self.max_images}] Screenshot saved: {filename}")
                success = True
            
            return success
            
        except Exception as error:
            print(f"❌ Failed to save image (index {index}): {error}")
            return False
    
    async def crawl(self):
        """Execute crawling task"""
        print("=" * 60)
        print("Starting to crawl captcha images")
        print("=" * 60)
        print(f"Target URL: {self.url}")
        print(f"Selector: {self.selector}")
        print(f"Output directory: {self.output_dir}")
        print(f"Max images: {self.max_images}")
        print(f"Download method: {self.download_method}")
        print("-" * 60)
        
        async with async_playwright() as p:
            # Launch browser
            browser = await p.chromium.launch(headless=self.headless)
            context = await browser.new_context(
                viewport={
                    'width': self.viewport['width'],
                    'height': self.viewport['height']
                }
            )
            page = await context.new_page()
            
            try:
                # Visit target page
                print("Accessing page...")
                await page.goto(self.url, wait_until='networkidle', timeout=30000)
                await asyncio.sleep(self.wait_time)
                
                success_count = 0
                fail_count = 0
                
                # Loop crawling
                for i in range(1, self.max_images + 1):
                    # Refresh captcha
                    if self.refresh_function:
                        try:
                            await page.evaluate(self.refresh_function)
                            await asyncio.sleep(self.delay)
                        except Exception as e:
                            print(f"⚠️ Failed to execute refresh function: {e}")
                    else:
                        # Default: reload page
                        await page.reload(wait_until='networkidle')
                        await asyncio.sleep(self.delay)
                    
                    # Save image
                    if await self.save_captcha_image(page, i):
                        success_count += 1
                    else:
                        fail_count += 1
                    
                    # Stop if too many failures
                    if fail_count > 10 and i > 10:
                        print("\n⚠️ Warning: Too many consecutive failures, stopping crawl")
                        break
                
                print("\n" + "=" * 60)
                print("Crawling completed!")
                print(f"Success: {success_count} images")
                print(f"Failed: {fail_count} images")
                print(f"Images saved in: {self.output_dir}")
                print("=" * 60)
                
            except Exception as error:
                print(f"❌ Error occurred during crawling: {error}")
            finally:
                await browser.close()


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
    
    crawler_config = config.get('crawler', {})
    
    if not crawler_config.get('url') or not crawler_config.get('captcha_selector'):
        print("❌ Configuration file must contain url and captcha_selector")
        return
    
    # Create crawler and execute
    crawler = CaptchaCrawler(crawler_config)
    asyncio.run(crawler.crawl())


if __name__ == "__main__":
    main()

