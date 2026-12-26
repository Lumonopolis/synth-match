export const $ = <T extends HTMLElement = HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
export const phone = matchMedia("(max-width: 860px)");

const icons: Record<string, string> = {
  load: "M12 16V4m0 0-5 5m5-5 5 5M4 20h16",
  save: "M12 4v12m0 0-5-5m5 5 5-5M4 20h16",
  bank: "M3 4h18v4H3zM3 12h18M3 17h18",
  plus: "M4 12h16M12 4v16",
  minus: "M4 12h16",
  midi: "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M7 13v2M9 9v2M12 7v2M15 9v2M17 13v2",
};

export function key(
  parent: Element,
  id: string,
  legend: string,
  title: string,
  symbol = "",
  color = "cream",
  lamp = false
) {
  const cell = document.createElement("div");
  cell.className = "cell";
  const label = document.createElement("label");
  label.htmlFor = id;
  label.className = "legend";
  label.textContent = legend;
  const button = document.createElement("button");
  button.className = "mk " + color;
  button.id = id;
  button.title = title;
  button.setAttribute("aria-label", title);
  let face = symbol;
  if (icons[symbol])
    face = `<svg viewBox="0 0 24 24"><path d="${icons[symbol]}" fill="none" stroke="currentColor" stroke-width="2.3"/></svg>`;
  if (symbol === "play") face = '<svg viewBox="0 0 24 24"><path d="M6 3v18l14-9z"/><path d="M5 5h14v14H5z"/></svg>';
  if (symbol === "mic") face = '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="6"/></svg>';
  button.innerHTML = face + (lamp ? '<span class="pip"></span>' : "");
  cell.append(label, button);
  parent.append(cell);
  return button;
}

export function slider(el: HTMLElement, change: (value: number) => void) {
  let min = 0,
    max = 1,
    value = 0;
  const cap = el.querySelector<HTMLElement>(".cap");
  const delta = (n: number) => change(Math.min(max, Math.max(min, Math.round(n))));
  const coordinate = (e: PointerEvent) => (phone.matches ? e.clientX : -e.clientY);
  let start = 0,
    initial = 0,
    travel = 1;
  el.onpointerdown = (e) => {
    if (e.button !== 0 || !e.isPrimary) return;
    el.focus({ preventScroll: true });
    el.setPointerCapture(e.pointerId);
    el.classList.add("dragging");
    const rect = el.getBoundingClientRect();
    const inset = cap ? (phone.matches ? cap.offsetWidth : cap.offsetHeight) / 2 : 5;
    travel = (phone.matches ? rect.width : rect.height) - inset * 2;
    start = coordinate(e);
    if (cap && e.target !== cap)
      delta(min + ((start - (phone.matches ? rect.left : -rect.bottom) - inset) * (max - min)) / travel);
    initial = value;
  };
  el.onpointermove = (e) => {
    if (el.hasPointerCapture(e.pointerId)) delta(initial + ((coordinate(e) - start) * (max - min)) / travel);
  };
  el.onlostpointercapture = () => el.classList.remove("dragging");
  el.addEventListener(
    "wheel",
    (e) => {
      if (!e.deltaY) return;
      e.preventDefault();
      delta(value - Math.sign(e.deltaY));
    },
    { passive: false }
  );
  el.onkeydown = (e) => {
    const step: Record<string, number> = {
      ArrowUp: 1,
      ArrowRight: 1,
      ArrowDown: -1,
      ArrowLeft: -1,
      PageUp: 10,
      PageDown: -10,
      Home: min - value,
      End: max - value,
    };
    if (e.key in step) {
      e.preventDefault();
      delta(value + step[e.key]);
    }
  };
  return (lo: number, hi: number, current: number, text: string) => {
    min = lo;
    max = hi;
    value = current;
    el.setAttribute("aria-orientation", phone.matches ? "horizontal" : "vertical");
    el.setAttribute("aria-valuemin", String(min));
    el.setAttribute("aria-valuemax", String(max));
    el.setAttribute("aria-valuenow", String(value));
    el.setAttribute("aria-valuetext", text);
    el.style.setProperty("--position", String((value - min) / (max - min)));
    el.style.setProperty("--ridges", value + "px");
  };
}

export function repeat(button: HTMLButtonElement, step: () => void) {
  let timer = 0;
  function cancel() {
    clearTimeout(timer);
  }
  function tick() {
    step();
    timer = window.setTimeout(tick, 1000 / 12);
  }
  button.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    button.setPointerCapture(e.pointerId);
    step();
    timer = window.setTimeout(tick, 400);
  };
  button.onlostpointercapture = cancel;
  window.addEventListener("blur", cancel);
  button.onclick = (e) => {
    if (!e.detail) step();
  };
}
