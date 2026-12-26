const rooms = {
  adr: "York stone stairwell",
  boom_lav: "Classroom",
  doc: "Home foyer",
  custom: "Your room",
};

const path = (d: string, hatch = false) =>
  `<path pathLength="1" d="${d}" fill="${hatch ? "url(#hatch)" : "none"}"/>`;

function stairs(x: number, y: number, step: number, rise: number, count: number) {
  return path(`M${x} ${y}${`v-${rise}h${step}`.repeat(count)}m0 6L${x} ${y + 2}`);
}

function plan(key: keyof typeof rooms) {
  if (key === "custom") return '<rect x="10" y="8" width="330" height="116" stroke-dasharray="6 5"/>';
  const frame = path("M10 124V8H340V124H332V16H18V124Z", true)
    + path("M4 123H346v2H4Z M4 125h342v6H4Z", true);
  if (key === "adr") {
    return frame + stairs(61, 123, 8, 5, 10) + stairs(289, 73, -8, 5, 10)
      + path("M141 73H332v6H141Z M18 23H209v6H18Z", true);
  }
  if (key === "doc") {
    return frame + path("M18 60H151v7H18Z M18 38H151V60M34 38V60M74 38V60M114 38V60")
      + path("M18 60H151v7H18Z", true) + stairs(263, 123, -8, 4.5, 14)
      + path("M151 38L263 101v22 M207 70v22 M46 123V75H86V123 M305 123V47H332");
  }
  return frame + path("M18 32h14v52H18 M65 26h45v3H65z M240 26h45v3H240z M280 35h33v49H280z M296 35V84")
    + [45,105,165,225,285].map(x =>
      path(`M${x} 123v-23h31v3h-31m27 0v20m8 0v-14h13v-17m0 17v14`)).join("");
}

const index = document.querySelectorAll<HTMLButtonElement>("[data-preset]");
for (const button of index) {
  button.insertAdjacentHTML("afterbegin", `<svg viewBox="0 0 42 38" aria-hidden="true">
    <path pathLength="1" d="M22 2C40 1 43 34 21 36C1 37 -1 5 19 3Q29 1 33 8" stroke-width="1.8" stroke-linecap="round"/>
  </svg>`);
}

export function selectSheet(key: keyof typeof rooms) {
  for (const button of index) {
    if (button.dataset.preset === key && button.getAttribute("aria-pressed") === "true") {
      const pencil = button.querySelector("path")!;
      pencil.replaceWith(pencil.cloneNode());
    }
    button.setAttribute("aria-pressed", String(button.dataset.preset === key));
  }
  document.querySelector("figcaption")!.textContent = "Key plan · " + rooms[key];
  document.getElementById("plan")!.innerHTML = plan(key);
}

const settings = [
  ["deroom", "De-room", 0, 100, 5, 25],
  ["eq", "EQ", 0, 150, 5, 50],
  ["rev", "Reverb", 0, 150, 5, 50],
  ["tone", "Tone", 0, 200, 5, 50],
  ["rt60", "RT60 ×", 50, 200, 5, 50],
  ["drr", "DRR dB", -6, 6, .5, 2.5],
] as const;

type Setting = typeof settings[number][0];
function label(key: Setting, v: number, tick = false): string {
  if (key === "rt60") return (v / 100).toFixed(tick ? 1 : 2) + (tick ? "" : " ×");
  if (key === "drr") return (v > 0 ? "+" : "") + (tick ? String(v) : v.toFixed(1) + " DB").replace("-", "−");
  return String(v) + (tick ? "" : " %");
}

export function createRulers(update: () => void) {
  const controls = {} as Record<Setting, HTMLDivElement & { value: string }>;
  for (const [key, name, min, max, step, major] of settings) {
    const slider = controls[key] = Object.assign(document.createElement("div"), { value: "" });
    slider.id = "s-" + key;
    slider.className = "ruler";
    slider.tabIndex = 0;
    slider.setAttribute("role", "slider");
    slider.setAttribute("aria-label", name);
    slider.setAttribute("aria-valuemin", String(min));
    slider.setAttribute("aria-valuemax", String(max));
    slider.innerHTML = `<span>${name.toUpperCase()}</span><span class="scale"></span><span class="value"></span>`;
    const scale = slider.querySelector<HTMLElement>(".scale")!;
    const output = slider.querySelector<HTMLElement>(".value")!;
    const pct = (value: number) => ((value - min) / (max - min)) * 100 + "%";
    for (let v: number = min; v <= max; v += step) {
      const tick = document.createElement("span");
      tick.style.left = pct(v);
      if (v % major === 0) {
        tick.className = "major";
        tick.appendChild(document.createElement("b")).textContent = label(key, v, true);
      }
      scale.appendChild(tick);
    }
    function set(value: number, notify = true) {
      const v = Math.max(min, Math.min(max, Math.round(value / step) * step));
      if (slider.value === String(v)) return;
      slider.value = String(v);
      scale.style.setProperty("--point", pct(v));
      output.textContent = label(key, v);
      slider.setAttribute("aria-valuenow", String(v));
      slider.setAttribute("aria-valuetext", output.textContent);
      if (notify) update();
    }
    function adjust(e: PointerEvent) {
      const rect = scale.getBoundingClientRect();
      set(min + (max - min) * (e.clientX - rect.left) / rect.width);
    }
    slider.onpointerdown = e => {
      if (!e.isPrimary || e.button !== 0) return;
      slider.setPointerCapture(e.pointerId);
      if (e.pointerType === "mouse") adjust(e);
    };
    slider.onpointermove = slider.onpointerup = e => {
      if (slider.hasPointerCapture(e.pointerId)) adjust(e);
    };
    slider.onkeydown = e => {
      const v = Number(slider.value);
      const positions: Record<string, number> = {
        ArrowLeft: v - step, ArrowDown: v - step, ArrowRight: v + step, ArrowUp: v + step,
        PageUp: v + major, PageDown: v - major, Home: min, End: max,
      };
      if (e.key in positions) {
        e.preventDefault();
        set(positions[e.key]);
      }
    };
    slider.addEventListener("wheel", e => {
      if (!e.deltaY || e.ctrlKey) return;
      e.preventDefault();
      set(Number(slider.value) - Math.sign(e.deltaY) * step);
    }, { passive: false });
    slider.addEventListener("reset", () => set(key === "drr" ? 0 : 100, false));
    document.getElementById("rulers")!.append(slider);
  }
  return controls;
}
