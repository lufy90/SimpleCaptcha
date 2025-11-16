"""
验证码图片爬虫模块
使用 Playwright 从指定 URL 爬取验证码图片
"""

import asyncio
import os
from datetime import datetime
from pathlib import Path
from playwright.async_api import async_playwright
from PIL import Image
import json


class CaptchaCrawler:
    """验证码爬虫类"""
    
    def __init__(self, config):
        """
        初始化爬虫
        
        Args:
            config: 配置字典，包含 url, captcha_selector, output_dir 等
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
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    async def save_captcha_image(self, page, index):
        """
        保存验证码图片
        
        Args:
            page: Playwright 页面对象
            index: 图片索引
            
        Returns:
            bool: 是否成功保存
        """
        try:
            # 等待元素出现
            await page.wait_for_selector(self.selector, timeout=10000)
            
            # 获取元素
            element = await page.query_selector(self.selector)
            if not element:
                print(f"❌ 未找到选择器: {self.selector}")
                return False
            
            # 截图保存
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"captcha_{index:04d}_{timestamp}.png"
            filepath = self.output_dir / filename
            
            await element.screenshot(path=str(filepath))
            print(f"✓ [{index}/{self.max_images}] 已保存: {filename}")
            return True
            
        except Exception as error:
            print(f"❌ 保存图片失败 (索引 {index}): {error}")
            return False
    
    async def crawl(self):
        """执行爬取任务"""
        print("=" * 60)
        print("开始爬取验证码图片")
        print("=" * 60)
        print(f"目标URL: {self.url}")
        print(f"选择器: {self.selector}")
        print(f"输出目录: {self.output_dir}")
        print(f"最大数量: {self.max_images}")
        print("-" * 60)
        
        async with async_playwright() as p:
            # 启动浏览器
            browser = await p.chromium.launch(headless=self.headless)
            context = await browser.new_context(
                viewport={
                    'width': self.viewport['width'],
                    'height': self.viewport['height']
                }
            )
            page = await context.new_page()
            
            try:
                # 访问目标页面
                print("正在访问页面...")
                await page.goto(self.url, wait_until='networkidle', timeout=30000)
                await asyncio.sleep(self.wait_time)
                
                success_count = 0
                fail_count = 0
                
                # 循环爬取
                for i in range(1, self.max_images + 1):
                    # 刷新验证码
                    if self.refresh_function:
                        try:
                            await page.evaluate(self.refresh_function)
                            await asyncio.sleep(self.delay)
                        except Exception as e:
                            print(f"⚠️ 执行刷新函数失败: {e}")
                    else:
                        # 默认刷新页面
                        await page.reload(wait_until='networkidle')
                        await asyncio.sleep(self.delay)
                    
                    # 保存图片
                    if await self.save_captcha_image(page, i):
                        success_count += 1
                    else:
                        fail_count += 1
                    
                    # 如果失败次数过多，停止
                    if fail_count > 10 and i > 10:
                        print("\n⚠️ 警告: 连续失败次数过多，停止爬取")
                        break
                
                print("\n" + "=" * 60)
                print("爬取完成!")
                print(f"成功: {success_count} 张")
                print(f"失败: {fail_count} 张")
                print(f"图片保存在: {self.output_dir}")
                print("=" * 60)
                
            except Exception as error:
                print(f"❌ 爬取过程中发生错误: {error}")
            finally:
                await browser.close()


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
    
    crawler_config = config.get('crawler', {})
    
    if not crawler_config.get('url') or not crawler_config.get('captcha_selector'):
        print("❌ 配置文件中必须包含 url 和 captcha_selector")
        return
    
    # 创建爬虫并执行
    crawler = CaptchaCrawler(crawler_config)
    asyncio.run(crawler.crawl())


if __name__ == "__main__":
    main()

