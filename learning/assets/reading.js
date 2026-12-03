// 离线学习页的阅读增强。正文、锚点和自查线索在禁用脚本时仍可使用。
(() => {
  const title = document.querySelector('main h1');
  if (!title) return;

  const progress = document.createElement('div');
  progress.className = 'reading-progress';
  progress.setAttribute('aria-hidden', 'true');

  const backToTop = document.createElement('button');
  backToTop.type = 'button';
  backToTop.className = 'reading-top';
  backToTop.textContent = '返回顶部';
  backToTop.hidden = true;
  title.tabIndex = -1;
  document.body.append(progress, backToTop);

  function updateReadingPosition() {
    const remaining = document.documentElement.scrollHeight - window.innerHeight;
    const position = remaining > 0 ? window.scrollY / remaining : 0;
    progress.style.transform = `scaleX(${Math.max(0, Math.min(position, 1))})`;
    backToTop.hidden = window.scrollY < 350 && document.activeElement !== backToTop;
  }

  window.addEventListener('scroll', updateReadingPosition, { passive: true });
  window.addEventListener('resize', updateReadingPosition);
  window.addEventListener('pageshow', updateReadingPosition);
  document.addEventListener('toggle', updateReadingPosition, true);
  backToTop.addEventListener('blur', updateReadingPosition);
  backToTop.addEventListener('click', () => {
    title.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  });

  if (navigator.clipboard?.writeText) {
    const languages = { cpp: 'C++', sh: 'Shell', bash: 'Bash', json: 'JSON', python: 'Python', text: '文本' };
    document.querySelectorAll('main[data-copy-code] pre > code').forEach((code) => {
      const pre = code.parentElement;
      const frame = document.createElement('div');
      frame.className = 'reading-code';

      const header = document.createElement('div');
      header.className = 'reading-code-header';
      const label = document.createElement('span');
      const language = [...code.classList].find((name) => name.startsWith('language-'))?.slice(9);
      label.textContent = languages[language] ?? language ?? '示例';

      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'reading-copy';
      button.textContent = '复制';
      button.setAttribute('aria-label', '复制此示例');
      const status = document.createElement('span');
      status.setAttribute('role', 'status');
      let resetStatus;
      button.addEventListener('click', async () => {
        clearTimeout(resetStatus);
        status.textContent = '';
        try {
          await navigator.clipboard.writeText(code.textContent);
          status.textContent = '已复制';
        } catch {
          status.textContent = '复制失败，可手动选取';
        }
        resetStatus = setTimeout(() => { status.textContent = ''; }, 2500);
      });

      header.append(label, status, button);
      pre.before(frame);
      frame.append(header, pre);
    });
  }

  updateReadingPosition();
})();
