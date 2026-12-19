const { chromium } = require('playwright');
(async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1920, height: 1200 } });
  for (let i = 2; i < process.argv.length; i += 2) {
    await p.goto('file://' + process.argv[i]); await p.screenshot({ path: process.argv[i + 1], type: 'jpeg', quality: 84 });
  }
  await b.close(); })();
