"""Capture real browser-rendered screenshots of the saved score reports."""
from playwright.sync_api import sync_playwright
from src.data import ROOT


def main():
    folder = ROOT / 'reports/screenshots'
    folder.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, device_scale_factor=1)
        for name in ['01_baseline', '02_loss', '03_tuning', '04_final']:
            page.goto((ROOT / f'reports/{name}.html').as_uri())
            page.wait_for_function('Array.from(document.images).every(i => i.complete)')
            assert page.locator('body').evaluate('(el) => el.scrollWidth <= window.innerWidth'), 'Horizontal overflow'
            page.screenshot(path=str(folder / f'{name}.png'), full_page=True)
            print('Captured', name)
        browser.close()


if __name__ == '__main__':
    main()
