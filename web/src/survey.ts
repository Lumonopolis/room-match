const rooms = {
  adr: "Lecture hall",
  boom_lav: "Classroom",
  doc: "Office",
  custom: "Your room",
};

const path = (d: string, hatch = false) =>
  `<path pathLength="1" d="${d}" fill="${hatch ? "url(#hatch)" : "none"}"/>`;

function plan(key: keyof typeof rooms) {
  if (key === "custom") return '<rect x="10" y="8" width="330" height="116" stroke-dasharray="6 5"/>';
  const frame = path("M10 124V8H340V124H332V16H18V124Z", true)
    + path("M4 123H346v2H4Z M4 125h342v6H4Z", true);
  if (key === "adr") {
    // Stepped lecture hall section: raked tiers, lectern & board, acoustic ceiling baffles
    const tiers = path("M18 123V56H54v11h32v11h32v11h32v11h32v11h32v12H18Z", true);
    const desks = [58, 90, 122, 154, 186].map((x, i) => {
      const y = 67 + i * 11;
      return path(`M${x} ${y}v-12h16v3h-16m22 9v-8h7v8`);
    }).join("");
    const baffles = [64, 114, 164, 214, 264].map(x => path(`M${x} 16v11l24 5v-16`)).join("");
    const lectern = path("M258 123v-24h16v24m-4-24l8-6h4m42-55v46h6V38z");
    return frame + tiers + desks + baffles + lectern;
  }
  if (key === "doc") {
    // Compact office section: desk, monitor, task chair, bookshelf, window bay & acoustic panel
    const windowBay = path("M18 32h14v56H18 M25 32V88 M18 60h14");
    const desk = path("M72 123V86H156V123 M72 90H156 M102 86V64H136V86 M119 86V90");
    const chair = path("M174 123v-14m-10 0h20m-10 0v-12h16v-22m-16 22h-4");
    const shelf = path("M264 123V42H324V123 M264 62H324 M264 82H324 M264 102H324 M280 62V48 M290 62V50 M302 82V68");
    const ceiling = path("M106 24h76v4h-76z", true) + path("M212 24h36v4h-36z", true);
    return frame + windowBay + desk + chair + shelf + ceiling;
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
