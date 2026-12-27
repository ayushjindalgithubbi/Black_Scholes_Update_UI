/*
 * Rolls figures from their previous value to the new one.
 *
 * Every figure in the page is plain text holding the final value (see components/metrics.py). This script only adds
 * movement: when an element with data-key appears or changes, its digits run from the last value seen for that key.
 * It does nothing when the reader prefers reduced motion, and the exact original text is always restored at the end.
 * It also puts the cursor in the search field when the instrument finder opens, and on a phone, where the open sidebar covers
 * the page, it closes the sidebar once a page or an instrument has been chosen.
 */

const DURATION = 520;
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

function format(value, { digits, prefix, suffix, signed }) {
  const text = Math.abs(value).toLocaleString("en-US", { minimumFractionDigits: +digits, maximumFractionDigits: +digits });
  const zero = Number(Math.abs(value).toFixed(+digits)) === 0;
  const sign = zero ? "" : value < 0 ? "\u2212" : signed === "1" ? "+" : "";
  return `${prefix}${sign}${text}${suffix}`;
}

export default function () {
  if (window.__quantMotion) return; // one observer per page, however often Streamlit calls this
  window.__quantMotion = true;
  const last = new Map();
  const settled = new WeakMap();

  function roll(el) {
    const target = Number(el.dataset.value);
    if (settled.get(el) === el.dataset.value || !Number.isFinite(target)) return;
    settled.set(el, el.dataset.value);
    const from = last.has(el.dataset.key) ? last.get(el.dataset.key) : 0;
    last.set(el.dataset.key, target);
    if (from === target || reduced.matches || document.hidden) return;
    const final = format(target, el.dataset);
    const start = performance.now();
    const step = (now) => {
      if (!el.isConnected || settled.get(el) !== String(el.dataset.value)) return;
      const t = Math.min((now - start) / DURATION, 1);
      el.textContent = t < 1 ? format(from + (target - from) * (1 - (1 - t) ** 3), el.dataset) : final;
      if (t < 1) requestAnimationFrame(step);
    };
    el.textContent = format(from, el.dataset);
    requestAnimationFrame(step);
  }

  /** The instrument finder opens ready to type in. */
  function focusFinder() {
    const field = document.querySelector('[role="dialog"] .st-key-search_query input');
    if (!field || field.dataset.focused) return;
    field.dataset.focused = "1";
    field.focus();
  }

  const PICKED = '.st-key-side_nav [data-testid="stRadioOption"], [role="dialog"] [class*="st-key-pick_"] button, [role="dialog"] .st-key-search_exact button';
  document.addEventListener("click", (event) => {
    if (window.innerWidth > 768 || !event.target.closest?.(PICKED)) return;
    setTimeout(() => document.querySelector('[data-testid="stSidebar"][data-collapsed="false"] [data-testid="stSidebarCollapseButton"] button')?.click(), 250);
  }, true); // on the way down, because the controls stop their clicks from travelling back up

  const scan = () => {
    document.querySelectorAll(".q-num[data-key]").forEach(roll);
    focusFinder();
  };
  let queued = false;
  new MutationObserver(() => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      scan();
    });
  }).observe(document.body, { childList: true, subtree: true });
  scan();
}
