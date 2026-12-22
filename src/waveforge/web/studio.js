const $ = (id) => document.getElementById(id);
const ops = {
  trim: [
    "Trim",
    "Keep the selected interval.",
    {
      trim_start: ["Start · s", 0, 0, 9.99, 0.01],
      trim_end: ["End · s", 9, 0.01, 10, 0.01],
    },
  ],
  channels: [
    "Channels",
    "Index starts at zero for Select.",
    {
      channels: ["Mode", ["mono", "select"]],
      channel_index: ["Index", 0, 0, 63, 1],
    },
  ],
  rate: [
    "Resample",
    "Change sample rate without changing pitch.",
    { sample_rate: ["Rate · Hz", 16000, 8000, 96000, 1] },
  ],
  normalize: [
    "Normalize",
    "Shared gain across channels. 1 = full scale.",
    {
      normalization: ["Level", ["peak", "rms"]],
      target: ["Target", 0.9, 0.01, 1, 0.01],
    },
  ],
  speed: [
    "Speed perturbation",
    "Changes pitch and duration.",
    { rate: ["Rate ×", 1.05, 0.5, 2, 0.01] },
  ],
  stretch: [
    "Time stretch",
    "Preserves pitch approximately.",
    { rate: ["Rate ×", 0.95, 0.5, 2, 0.01] },
  ],
  noise: [
    "White noise",
    "Higher SNR adds less noise.",
    { level: ["SNR · dB", 25, 0, 80, 1] },
  ],
  rir: [
    "Room reverb",
    "Synthetic room impulse response.",
    {
      room: ["Room", ["Small Room", "Large Room"]],
      wet: ["Wet fraction", 0.35, 0, 1, 0.01],
      tail: ["Tail", ["full", "trim"]],
    },
  ],
  fade: [
    "FadeOutIn",
    "Random dips as a fraction of stage duration.",
    {
      segments: ["Count", 4, 1, 100, 1],
      ratio: ["Length · %", 3, 0.1, 50, 0.1],
    },
  ],
  spec: [
    "SpecAugment",
    "Features only · exports masked NPZ alongside WAV.",
    {
      time_masks: ["Time masks", 2, 1, 10, 1],
      time_width: ["Max frames", 25, 1, 200, 1],
      frequency_masks: ["Band masks", 2, 1, 10, 1],
      frequency_width: ["Max bins", 10, 1, 96, 1],
    },
  ],
};
let clips = [],
  current,
  busy = false,
  settings;
const choose = $("choose"),
  plots = $("plots"),
  chain = $("chain");
for (const [id, [name]] of Object.entries(ops))
  choose.add(new Option(name, id));
function invalidate(status = "Pending changes") {
  document.querySelectorAll("audio").forEach((a) => a.pause());
  observer?.disconnect();
  plots.replaceChildren();
  if (current)
    $("info").textContent =
      "Source · " + current.rate + " Hz · " + current.channels + " ch";
  $("save").disabled = true;
  $("state").textContent = status;
  $("message").textContent = "";
  $("hint").textContent = $("policy").selectedIndex
    ? "Crop the end or append silence after effects."
    : "Keep transformed length, including any tail.";
}
$("controls").oninput = () => invalidate();
choose.onchange = () => {
  const id = choose.value;
  if (!id) return;
  const [name, help, fields] = ops[id],
    box = document.createElement("details");
  box.id = id;
  box.open = true;
  box.innerHTML =
    "<summary>⌄ " +
    name +
    '<button type=button aria-label="Remove ' +
    name +
    '">×</button></summary><p>' +
    help +
    "</p>";
  for (const [key, [label, value, min, max, step]] of Object.entries(fields)) {
    box.insertAdjacentHTML(
      "beforeend",
      "<label>" +
        label +
        (Array.isArray(value)
          ? '<select name="' +
            key +
            '">' +
            value.map((v) => "<option>" + v + "</option>").join("") +
            "</select>"
          : '<input required type=number name="' +
            key +
            '" value="' +
            value +
            '" min="' +
            min +
            '" max="' +
            max +
            '" step="' +
            step +
            '">') +
        "</label>",
    );
  }
  const option = choose.selectedOptions[0];
  option.disabled = true;
  choose.value = "";
  box.querySelector("button").onclick = () => {
    box.remove();
    option.disabled = false;
    invalidate();
  };
  const rank = (k) =>
    Math.min(Object.keys(ops).indexOf(k), k === "spec" ? 5 : 4);
  for (const el of chain.children) el.open = false;
  chain.insertBefore(
    box,
    [...chain.children].find((el) => rank(el.id) > rank(id)) || null,
  );
  invalidate();
};
function lock(flag) {
  busy = flag;
  $("controls").inert = $("list").inert = $("add").disabled = flag;
}
function library() {
  $("count").textContent = clips.filter((c) => c.key).length;
  $("list").replaceChildren();
  for (const c of clips) {
    const div = document.createElement("div");
    div.className =
      "clip " + (c === current ? "active" : c.error ? "error" : "");
    const b = document.createElement("button");
    b.textContent = c.file.name;
    const sub = document.createElement("span");
    sub.textContent = c.error || c.rate + " Hz · " + c.channels + " ch";
    b.append(sub);
    b.disabled = !!c.error;
    b.onclick = () => select(c);
    const x = document.createElement("button");
    x.textContent = "×";
    x.ariaLabel = "Remove " + c.file.name;
    x.onclick = () => {
      clips = clips.filter((v) => v !== c);
      if (current === c) select(clips.find((v) => v.key));
      else library();
    };
    div.append(b, x);
    $("list").append(div);
  }
}
async function request(action, c, run) {
  const response = await fetch("/" + action, {
    method: "POST",
    body: c.file,
    headers: {
      "X-Settings": encodeURIComponent(
        JSON.stringify({
          name: c.file.name,
          copy: c.copy,
          key: c.key,
          settings,
          run,
        }),
      ),
    },
  });
  const data = await response.json();
  if (!response.ok) throw Error(data);
  return data;
}
async function ingest(files) {
  if (busy || !files.length) return;
  lock(true);
  invalidate("Checking files…");
  for (const file of files) {
    const c = {
      file,
      copy: clips
        .filter((v) => v.file.name === file.name)
        .reduce((n, v) => Math.max(n, v.copy + 1), 0),
    };
    try {
      Object.assign(c, await request("inspect", c));
    } catch (e) {
      c.error = e.message;
    }
    clips.push(c);
    library();
  }
  lock(false);
  select(current || clips.find((c) => c.key));
}
$("add").onclick = () => $("files").click();
$("files").onchange = (e) => {
  ingest([...e.target.files]);
  e.target.value = "";
};
document.ondragover = (e) => e.preventDefault();
document.ondrop = (e) => {
  e.preventDefault();
  ingest([...e.dataTransfer.files]);
};
function select(c) {
  current = c;
  library();
  $("titleText").textContent = c ? c.file.name : "Compare audio";
  $("info").textContent = c
    ? c.rate + " Hz　·　" + c.channels + " channels　·　10 seconds"
    : "Import a valid 10-second clip.";
  invalidate(c ? "Pending changes" : "No valid clip");
  if (c) $("controls").requestSubmit();
}
const palette = [
  [16, 17, 42],
  [56, 38, 128],
  [181, 57, 150],
  [250, 120, 88],
  [255, 243, 166],
];
function plot(canvas, d, maxHz) {
  const ctx = canvas.getContext("2d"),
    w = canvas.clientWidth,
    h = canvas.clientHeight;
  canvas.width = w * 2;
  canvas.height = h * 2;
  ctx.scale(2, 2);
  const mel = (f) =>
    f < 1000 ? f * 0.015 : 15 + (Math.log(f / 1000) * 27) / Math.log(6.4);
  const y = (f) => (h - 30) * (1 - mel(f) / mel(maxHz)) + 6;
  const img = document.createElement("canvas");
  img.width = d.pixels[0].length;
  img.height = d.hz.length;
  const g = img.getContext("2d"),
    data = g.createImageData(img.width, img.height);
  d.pixels.forEach((row, j) =>
    row.forEach((v, k) => {
      const n = Math.min(3.999, Math.max(0, (v + 100) / 30)),
        i = Math.floor(n);
      const offset = ((img.height - j - 1) * img.width + k) * 4;
      for (let a = 0; a < 3; a++)
        data.data[offset + a] =
          palette[i][a] + (palette[i + 1][a] - palette[i][a]) * (n - i);
      data.data[offset + 3] = 255;
    }),
  );
  g.putImageData(data, 0, 0);
  ctx.drawImage(img, 39, y(d.rate / 2), w - 56, y(0) - y(d.rate / 2));
  ctx.font = "11px system-ui";
  ctx.fillStyle = "#b8bfd1";
  for (let i = 0; i <= 4; i++) {
    const m = (i * mel(maxHz)) / 4,
      f = m < 15 ? m / 0.015 : 1000 * Math.pow(6.4, (m - 15) / 27);
    ctx.textAlign = "right";
    ctx.fillText(i ? (f / 1000).toFixed(2) : "kHz", 34, y(f) + 3);
    ctx.textAlign = "center";
    ctx.fillText(
      +((d.seconds * i) / 4).toFixed(2) + "s",
      39 + (i * (w - 56)) / 4,
      h - 6,
    );
  }
}
let observer;
function compare({ original, edited }) {
  observer?.disconnect();
  observer = new ResizeObserver((entries) =>
    entries.forEach(({ target }) =>
      plot(
        target,
        target.dataset.track === "Original" ? original : edited,
        Math.max(original.rate, edited.rate) / 2,
      ),
    ),
  );
  for (const [name, d] of Object.entries({
    Original: original,
    Edited: edited,
  })) {
    const card = document.createElement("article");
    card.innerHTML =
      "<div class=row><b>" +
      name +
      "</b><span class=meta>" +
      d.seconds.toFixed(3) +
      " s　·　" +
      d.rate +
      " Hz　·　" +
      d.channels +
      " ch</span></div><canvas></canvas><audio controls></audio>";
    const a = card.querySelector("audio"),
      canvas = card.querySelector("canvas");
    canvas.dataset.track = name;
    a.src = "data:audio/wav;base64," + d.wav;
    a.onplay = () =>
      plots.querySelectorAll("audio").forEach((other) => {
        if (other !== a) other.pause();
      });
    a.onerror = () => {
      if (a.isConnected)
        $("message").textContent = "Browser cannot play this WAV format.";
    };
    plots.append(card);
    observer.observe(canvas);
  }
}
$("controls").onsubmit = async (e) => {
  e.preventDefault();
  if (busy || !current) return;
  lock(true);
  invalidate("Rendering…");
  settings = {
    fixed: !!$("policy").selectedIndex,
    seed: +$("seed").value,
    chain: {},
  };
  for (const box of chain.children)
    settings.chain[box.id] = Object.fromEntries(
      [...box.querySelectorAll("input,select")].map((el) => [
        el.name,
        el.type === "number" ? +el.value : el.value,
      ]),
    );
  try {
    const data = await request("preview", current);
    compare(data);
    $("message").textContent = [
      ...data.edited.skipped,
      data.edited.peak
        ? "Peaks exceed full scale. Playback may clip. Float WAV retains peaks."
        : "",
    ].join(" ");
    $("state").textContent =
      "Applied · " + (settings.fixed ? "Fixed 10 s" : "Natural");
    $("save").disabled = false;
    $("info").textContent =
      Object.keys(settings.chain)
        .map((id) => ops[id][0])
        .join(" → ") || "Source audio · No operations";
    if (settings.chain.spec)
      $("info").textContent += " · Masks affect features only";
  } catch (e) {
    invalidate("Failed");
    $("message").textContent = e.message;
  } finally {
    lock(false);
  }
};
$("save").onclick = async () => {
  lock(true);
  $("save").disabled = true;
  const run = crypto.randomUUID(),
    errors = [],
    valid = clips.filter((c) => c.key);
  let folder = "",
    done = 0;
  for (const c of valid) {
    $("message").textContent =
      "Processing " + ++done + " / " + valid.length + " · " + c.file.name;
    try {
      folder = (await request("save", c, run)).folder;
    } catch (e) {
      errors.push(c.file.name + " — " + e.message);
    }
  }
  $("message").textContent =
    "Saved " +
    (done - errors.length) +
    " of " +
    done +
    " valid clips " +
    folder.slice(folder.lastIndexOf("exports/")) +
    "\n" +
    errors.join("\n");
  lock(false);
  $("save").disabled = false;
};
invalidate("Ready to import");
