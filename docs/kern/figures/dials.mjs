// The figures of 'kern_dials.md': written by geobench's reports/kern-two-dials/draw.py.
const DATA = JSON.parse(`{"lengths":[0.25,0.5,1.0,2.0,4.0,8.0,16.0,32.0],"ridges":[1e-06,1e-05,0.0001,0.001,0.01,0.1,1.0,10.0,100.0,1000.0],"far":{"learn":2015,"guess":1553,"slant":50},"edges":[12,16,20,24,28,32,36,40,44,48,52,56,60,64,68],"sizes":[{"many":50,"line":[0.7961704584169108,0.787726552546139,0.7746778908047004,0.8103865439224339,0.8164487588493062],"bell":[0.7359856479537961,0.7185847102661337,0.7073382309887025,0.7426199473452976,0.7747776417816781]},{"many":100,"line":[0.7675850344785339,0.7836711217012342,0.76562013801717,0.7781703016216484,0.7952728785625485],"bell":[0.702700652430053,0.6988274443475252,0.7023201483309504,0.7018780192193059,0.7290402669686364]},{"many":200,"line":[0.7659139797816686,0.7825990535969716,0.7627354220280604,0.7777415158039893,0.7880855628134938],"bell":[0.6834638492520673,0.7094291602792173,0.6846761787328327,0.704459815826223,0.6917687249509962]},{"many":500,"line":[0.764777217758757,0.7718034195904833,0.7681271753479273,0.774070139324116,0.7746499762616189],"bell":[0.6783177858384725,0.6935942525735013,0.676101765379505,0.6842004175283326,0.6817981051483007]},{"many":1000,"line":[0.7635364277668265,0.7660835495794817,0.7653573098463075,0.7669648991674104,0.7677498028582258],"bell":[0.674116708588575,0.6758200310583441,0.6757576680023037,0.674219070144374,0.6759891593317229]},{"many":2000,"line":[0.7643580269910235,0.7644766843377913,0.7643425211791434,0.7661308242288757,0.765845169058964],"bell":[0.6718715358294731,0.6719122995525859,0.672347901945311,0.6730314224477212,0.6727274901709607]}],"beyond":{"line":{"edge":1.2707656925150732,"lean":-0.708747992385339,"bins":[-0.09920141070849671,-0.2379280154882764,-0.03755847079248188,-0.01373049231336864,-0.002410231307108963,-0.0008650317495799123,0.09591784805636294,-0.006891389840564188,-0.012352549278692879,-0.08062890513397147,-0.17073650261935164,-0.5640919969249109,-1.0658190205255031,-1.8167758151379152],"new_days":0.7640976574790872,"new_days_edge":0.9638389727896134},"short":{"edge":5.051884609928206,"lean":1.4048271239888759,"bins":[-0.007280993364433404,-0.015329572488280974,0.005453645838072825,0.0060222845747188855,0.005797891785695532,-0.010208584173122317,0.03269912568472212,-0.04232083074405307,0.013511697898716873,0.16867580423147163,1.3090949081349976,0.8831737011079852,1.8832391872735161,2.4521448952242397],"new_days":0.7408897010399353,"new_days_edge":0.9544537503163164},"bell":{"edge":1.238704973997775,"lean":-0.13420203115126425,"bins":[-0.005136625227484852,-0.10211934162081476,0.06086398558957756,0.04389526797088132,-0.010460165479218799,-0.03456008288655594,0.049491858032424126,-0.03307284815577691,0.011780222214658636,0.027221824168827655,0.17855161654512555,-0.08221312241788593,-0.24992571788443518,-0.7565899266287426],"new_days":0.6697583874729554,"new_days_edge":0.8378714652802699},"both":{"edge":1.386799548449059,"lean":-0.6564066458020366,"bins":[0.05830294072813894,-0.04633163686150325,0.00513135450712082,0.019983345798532573,0.004001292288910343,-0.017599873187791035,0.035896329116498364,-0.036254280244686826,0.0097347069375949,0.004429702217075833,0.007577959904472969,-0.4807448072063589,-1.0802035265253582,-1.968471299227413],"new_days":0.6792053563725181,"new_days_edge":0.8492992322109253}},"seen":[[0.0,0.0,0.001,0.005,0.046,0.32,1.751,3.837,4.492,4.576],[0.004,0.021,0.062,0.143,0.246,0.396,1.083,2.835,4.231,4.545],[0.23,0.3,0.358,0.417,0.477,0.543,0.784,1.756,3.58,4.436],[0.468,0.504,0.531,0.55,0.567,0.595,0.703,1.269,2.986,4.304],[0.556,0.564,0.574,0.585,0.601,0.623,0.712,1.253,3.138,4.363],[0.58,0.589,0.601,0.612,0.625,0.651,0.81,1.911,3.88,4.5],[0.602,0.611,0.623,0.634,0.658,0.729,1.226,3.113,4.359,4.561],[0.622,0.632,0.641,0.666,0.721,0.9,2.219,4.054,4.524,4.579]],"one_out":[[2.97,2.97,2.97,2.97,2.971,3.012,3.391,4.215,4.541,4.585],[3.43,2.924,2.275,1.764,1.532,1.524,1.857,3.087,4.277,4.554],[6.627,2.579,1.235,0.922,0.842,0.845,1.047,1.873,3.616,4.445],[1.782,0.969,0.724,0.677,0.655,0.67,0.774,1.313,3.011,4.312],[0.826,0.646,0.624,0.633,0.634,0.648,0.73,1.27,3.154,4.369],[0.635,0.636,0.635,0.636,0.639,0.659,0.817,1.926,3.89,4.506],[0.636,0.637,0.64,0.645,0.665,0.735,1.236,3.127,4.365,4.566],[0.64,0.645,0.651,0.673,0.726,0.906,2.233,4.063,4.529,4.584]],"days":[[3.33,3.33,3.33,3.33,3.332,3.376,3.723,4.347,4.567,4.596],[3.955,3.527,2.817,2.159,1.819,1.783,2.143,3.368,4.35,4.57],[8.011,3.609,1.926,1.236,1.074,1.051,1.239,2.122,3.786,4.476],[3.474,1.475,0.975,0.795,0.749,0.774,0.881,1.455,3.226,4.36],[1.105,0.759,0.68,0.683,0.682,0.69,0.76,1.355,3.297,4.403],[0.686,0.689,0.68,0.67,0.656,0.667,0.833,2.028,3.957,4.523],[0.684,0.674,0.658,0.654,0.672,0.743,1.287,3.218,4.393,4.578],[0.661,0.656,0.66,0.681,0.734,0.928,2.322,4.111,4.544,4.594]],"free":[[998.996,998.964,998.645,995.521,968.839,820.58,417.799,84.793,9.775,0.994],[997.95,991.151,961.763,881.706,725.884,492.041,231.247,60.954,8.947,0.962],[776.452,667.861,544.686,415.347,288.798,174.647,84.27,28.898,6.223,0.8],[342.266,268.098,201.248,143.098,94.681,56.482,28.729,11.58,3.203,0.477],[138.455,105.024,76.85,53.575,35.186,21.055,11.078,4.914,1.379,0.192],[63.301,47.848,34.598,24.17,15.663,9.596,5.219,2.294,0.496,0.058],[33.369,25.572,18.081,12.823,8.594,5.061,2.999,1.019,0.146,0.015],[19.634,14.634,11.64,7.778,4.801,3.492,1.735,0.342,0.038,0.004]],"values":[[8.03,7.34,7.1,6.73,5.71,5.48,5.37,5.29,5.05,5.03,4.9,4.49,4.39,4.26,4.09,3.99,3.97,3.96,3.89,3.89,3.85,3.84,3.81,3.7,3.68,3.64,3.63,3.59,3.54,3.52,3.48,3.41,3.38,3.37,3.33,3.29,3.25,3.23,3.15,3.14,3.12,3.09,3.07,3.05,3.0,2.96,2.94,2.93,2.85,2.82,2.81,2.78,2.76,2.74,2.72,2.72,2.7,2.67,2.67,2.62],[38.1,30.7,27.6,23.3,21.4,18.8,17.9,15.8,15.5,15.1,14.0,13.2,12.4,11.5,11.1,10.7,10.5,10.4,10.2,9.73,9.66,8.96,8.65,8.58,8.32,7.93,7.79,7.66,7.49,7.31,6.95,6.76,6.68,6.56,6.42,6.32,6.17,6.08,5.9,5.66,5.59,5.41,5.33,5.18,5.09,5.02,4.9,4.83,4.66,4.61,4.51,4.49,4.42,4.4,4.34,4.26,4.14,4.04,4.04,4.0],[113.0,84.1,72.8,47.8,42.6,34.9,28.8,27.1,23.5,22.7,21.6,18.3,15.9,15.3,13.8,11.3,10.7,10.3,9.68,9.38,8.64,8.08,7.49,6.95,6.64,6.34,5.66,5.22,4.99,4.68,4.47,4.38,4.24,4.01,3.91,3.69,3.63,3.43,3.28,3.07,2.93,2.85,2.67,2.62,2.55,2.42,2.26,2.22,2.03,2.0,1.96,1.86,1.84,1.74,1.69,1.64,1.63,1.61,1.51,1.49],[150.0,86.0,68.7,44.7,30.2,23.4,18.3,14.0,10.9,8.37,7.34,5.97,4.31,4.16,3.44,3.28,2.74,2.62,2.25,1.73,1.52,1.36,1.28,1.14,1.13,1.01,0.891,0.797,0.758,0.698,0.674,0.64,0.492,0.468,0.454,0.403,0.337,0.332,0.296,0.276,0.251,0.239,0.208,0.201,0.185,0.181,0.164,0.16,0.141,0.123,0.117,0.103,0.101,0.095,0.0928,0.0866,0.0815,0.077,0.0724,0.0686],[84.1,50.0,27.3,14.5,7.5,5.21,4.12,2.48,1.62,1.02,0.895,0.49,0.406,0.308,0.286,0.249,0.198,0.178,0.139,0.111,0.101,0.0761,0.0624,0.0512,0.0445,0.0325,0.0263,0.0248,0.02,0.0173,0.016,0.0136,0.0125,0.0104,0.00955,0.00881,0.00781,0.00644,0.00542,0.0047,0.00438,0.00403,0.00368,0.00253,0.00246,0.00216,0.00196,0.00162,0.00131,0.0012,0.00105,0.000896,0.000873,0.000831,0.000756,0.000637,0.000586,0.000572,0.000521,0.000468],[27.9,17.2,8.13,3.27,0.877,0.519,0.382,0.239,0.139,0.0798,0.0712,0.0372,0.0223,0.0113,0.00741,0.0065,0.00636,0.0053,0.00374,0.00355,0.00253,0.00172,0.00148,0.00116,0.000988,0.000637,0.000497,0.000403,0.000255,0.000224,0.000159,0.000147,9.88e-05,8.27e-05,7.8e-05,6.28e-05,5.86e-05,5.3e-05,5.02e-05,4.1e-05,3.82e-05,2.56e-05,2.24e-05,1.8e-05,1.64e-05,1.3e-05,1.18e-05,1.06e-05,8.64e-06,7.05e-06,5.92e-06,4.84e-06,4.53e-06,3.83e-06,3.4e-06,2.62e-06,2.21e-06,1.98e-06,1.4e-06,1.31e-06],[7.57,4.71,2.14,0.803,0.065,0.0364,0.0267,0.017,0.00946,0.0053,0.00474,0.00247,0.00134,0.000614,0.000151,0.000118,0.000109,9.69e-05,6.78e-05,6.65e-05,4.41e-05,2.94e-05,2.58e-05,1.99e-05,1.69e-05,1.06e-05,8.18e-06,6.78e-06,4e-06,3.29e-06,2.13e-06,1.36e-06,8.49e-07,6.23e-07,3.71e-07,3.46e-07,3.13e-07,2.58e-07,2.39e-07,2.09e-07,1.97e-07,1.77e-07,1.1e-07,9.28e-08,8.36e-08,6.61e-08,5.39e-08,4.74e-08,3.81e-08,3.04e-08,2.53e-08,2.03e-08,1.97e-08,1.57e-08,1.39e-08,1.09e-08,8.88e-09,7.94e-09,4.87e-09,4.6e-09],[1.93,1.2,0.543,0.2,0.00424,0.00234,0.00172,0.0011,0.000605,0.000337,0.000301,0.000157,8.29e-05,3.78e-05,2.49e-06,1.92e-06,1.75e-06,1.57e-06,1.11e-06,1.07e-06,7.08e-07,4.71e-07,4.14e-07,3.19e-07,2.7e-07,1.69e-07,1.29e-07,1.08e-07,6.28e-08,5.08e-08,3.26e-08,2.05e-08,1.16e-08,3.44e-09,2.5e-09,1.51e-09,1.41e-09,1.28e-09,1.06e-09,9.48e-10,8.47e-10,7.19e-10,4.44e-10,3.82e-10,3.42e-10,2.68e-10,2.16e-10,1.9e-10,1.53e-10,1.22e-10,1.01e-10,8.11e-11,7.88e-11,6.21e-11,5.51e-11,4.31e-11,3.5e-11,3.13e-11,1.88e-11,1.78e-11]],"few":{"x":[2.731,3.205,2.118,3.803,2.677,3.093,2.815,3.038,3.574,4.451,2.317,2.35,3.514,2.627,3.151,2.514,3.096,2.369,2.932,2.486,2.912,2.428,3.029,2.823,2.86,3.163,3.566,2.857,2.982,2.733,3.46,4.17,2.556,2.679,3.701,2.987,3.107,3.643,3.611,3.455,3.988,3.929,3.53,3.52,2.139,3.527,3.394,3.449,3.752,3.519,2.889,3.086,3.086,2.696,2.859,3.309,2.904,3.64,3.64,2.914],"y":[4.89,5.97,2.91,8.68,4.56,4.73,3.65,5.34,8.27,10.99,2.9,4.63,6.97,5.31,8.38,4.41,6.63,3.76,4.6,3.8,8.15,4.93,5.72,4.61,5.85,6.36,9.17,5.78,6.1,7.3,6.94,8.67,7.2,5.91,7.0,6.14,6.39,6.5,9.53,7.95,9.48,9.23,7.55,7.67,2.91,7.46,8.17,8.11,8.05,7.34,6.42,6.52,6.05,5.18,6.14,8.11,7.59,7.27,6.97,6.75]}}`);
const COLOURS = `html { --paper: #ffffff; --panel: #E4ECEF; --ink: #0E1E28; --muted: #4E616C; --rule: #C6D3D9; --f1: #eb6834; --f2: #8a5cd0; --f3: #1baa7a; --f4: #2a78d6; }
html.dark { --paper: #1c1917; --panel: #12212A; --ink: #DAE5EA; --muted: #8DA1AB; --rule: #23353F; --f1: #e76624; --f2: #9887ef; --f3: #00a888; --f4: #338ced; }`;
// ---- small tools
const make = (tag, parent, name = "", text = "") => { const e = document.createElement(tag); e.className = name; e.textContent = text; parent.append(e); return e; };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const num = (v, d = 1) => v.toFixed(d).replace(/^-(?=[0.]*$)/, "").replace("-", "−");
const count = (v) => (Math.round(v) || 0).toLocaleString("en-US").replace("-", "−");
const ink = (name) => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

function say(node, ...parts) {   // strings, and [value] in bold
  node.replaceChildren();
  for (const p of parts) Array.isArray(p) ? make("b", node, "", p[0]) : node.append(p);
}
function slider(parent, words, low, high, step, value, show) {
  const label = make("label", parent), text = make("span", label), input = make("input", label);
  Object.assign(input, { type: "range", min: low, max: high, step }); input.value = value;
  const put = () => say(text, words + " ", [show(+input.value)]);
  input.setAttribute("aria-label", words); put();
  return { input, get value() { return +input.value; }, set value(v) { input.value = v; put(); }, put };
}
const button = (parent, words, act) => { const b = make("button", parent, "", words); b.type = "button"; b.onclick = act; return b; };
function key(parent, entries) {   // [colour, words, "dot" | "band"]
  const row = make("div", parent, "key");
  for (const [colour, words, kind] of entries) { const s = make("span", row, kind === "dot" ? "dot" : "", words); s.style.setProperty("--k", `var(--${colour})`); if (kind === "band") { s.style.setProperty("--h", "9px"); s.style.setProperty("--o", "0.25"); } }
  return row;
}
// an SVG that is drawn again when its width changes; `draw(W)` returns [height, markup]
function plot(parent, alt, draw) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); parent.append(svg);
  svg.setAttribute("role", "img"); svg.setAttribute("aria-label", alt);
  let width = 0;
  const redraw = () => { const W = svg.clientWidth || svg.parentNode.clientWidth; if (!W) return; width = W; const [H, inside] = draw(W); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = H + "px"; svg.innerHTML = inside; };
  new ResizeObserver(() => { if (svg.clientWidth !== width) redraw(); }).observe(svg);
  return { svg, redraw };
}
const at = (svg, e) => { const b = svg.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
function hover(svg, move, leave) { svg.style.touchAction = "pan-y"; const go = (e) => move(...at(svg, e)); svg.addEventListener("pointermove", go); svg.addEventListener("pointerdown", go); svg.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") leave(); }); }
const path = (xs, ys) => { let s = "M"; for (let i = 0; i < xs.length; i++) s += (i ? "L" : "") + xs[i].toFixed(1) + "," + ys[i].toFixed(1); return s; };
const area = (xs, lo, hi) => path([...xs, ...[...xs].reverse()], [...hi, ...[...lo].reverse()]) + "Z";
const line = (d, colour, w = 2, more = "") => `<path d="${d}" fill="none" stroke="var(--${colour})" stroke-width="${w}" stroke-linejoin="round" ${more}/>`;
const fill = (d, colour, o = 0.18) => `<path d="${d}" fill="var(--${colour})" opacity="${o}"/>`;
const dot = (x, y, colour = "ink", r = 3.2) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="var(--${colour})" stroke="var(--paper)" stroke-width="1"/>`;
const text = (x, y, s, anchor = "middle", name = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="${anchor}" class="${name}">${s}</text>`;

// axes for a height (cm) against a distance (km); returns the two scales and the markup
function frame(W, H, [x0, x1], [y0, y1], o = {}) {
  const L = o.left ?? 36, R = 6, T = o.top ?? 18, B = o.bottom ?? 34;
  const X = (v) => L + ((v - x0) / (x1 - x0)) * (W - L - R), Y = (v) => T + ((y1 - v) / (y1 - y0)) * (H - T - B);
  let s = "";
  for (const v of o.yticks || [-20, 0, 20]) if (v >= y0 && v <= y1) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)"/>` + text(L - 6, Y(v) + 4, num(v, o.digits || 0), "end");
  const span = x1 - x0, step = [50, 100, 200, 250, 500, 1000, 2000, 5000].find((k) => span / k <= Math.max(3, W / 95)) || 5000;
  for (let v = Math.ceil(x0 / step - 1e-9) * step; !o.xticks && v <= x1 + 1e-9; v += step) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${H - B}" y2="${H - B + 4}" stroke="var(--muted)"/>` + (X(v) < W - 12 ? text(X(v), H - B + 16, count(v)) : "");
  for (const [v, w] of o.xticks || []) s += text(X(v), H - B + 16, w);
  s += text((L + W) / 2, H - 2, o.x || "distance along the ring, km") + text(0, 11, o.y || "sea level, cm from the mean", "start");
  return { X, Y, s, L, R, T, B, back: (px) => x0 + ((px - L) / (W - L - R)) * (x1 - x0), up: (py) => y1 - ((py - T) / (H - T - B)) * (y1 - y0) };
}


const dotted = (a, b) => { let t = 0; for (let i = 0; i < a.length; i++) t += a[i] * b[i]; return t; };
const backward = (L, b) => { const n = b.length, x = new Array(n); for (let i = n - 1; i >= 0; i--) { let v = b[i]; for (let k = i + 1; k < n; k++) v -= L[k][i] * x[k]; x[i] = v / L[i][i]; } return x; };
const unpack = (s, Kind) => new Kind(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
const range = (a, b, step) => Array.from({ length: Math.round((b - a) / step) + 1 }, (_, i) => a + i * step);
const spaced = (box) => { const g = make("div", box, "group"); g.style.margin = "0.5rem 0"; return g; };
const choose = (box, entries, first, act) => { const g = spaced(box), all = entries.map(([k, w]) => [k, button(g, w, () => set(k))]); const set = (k) => { all.forEach(([q, b]) => b.setAttribute("aria-pressed", q === k)); act(k); }; return () => set(first); };
const rgb = (name) => { const h = ink(name).replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
const mix = (a, b, t) => a.map((v, k) => Math.round(v + (b[k] - v) * clamp(t, 0, 1)));
const onTheme = (act) => new MutationObserver(act).observe(document.documentElement, { attributeFilter: ["class", "data-theme"] });
function scale(parent, low, high, colour) { const g = make("div", parent, "line"); g.style.cssText = "display:flex;gap:0.5rem;align-items:center;margin:0.3rem 0"; make("span", g, "", low); const c = make("span", g); c.style.cssText = "flex:0 1 9rem;height:9px;border-radius:2px"; const paint = () => (c.style.background = `linear-gradient(90deg, ${range(0, 10, 1).map((k) => `rgb(${colour(k / 10)})`).join(",")})`); paint(); onTheme(paint); make("span", g, "", high); }
const halves = (box, words) => { const two = make("div", box, "row"); return words.map((w) => { const c = make("div", two); make("b", c, "", w); return c; }); };
const quiet = (box) => { const out = make("div", box, "say"); out.style.minHeight = "2.8em"; return out; };
function cholesky(A) { const n = A.length, L = A.map((r) => r.slice()); for (let j = 0; j < n; j++) { for (let i = j; i < n; i++) { let v = L[i][j]; for (let k = 0; k < j; k++) v -= L[i][k] * L[j][k]; L[i][j] = i === j ? Math.sqrt(Math.max(v, 1e-9)) : v / L[j][j]; } for (let k = j + 1; k < n; k++) L[j][k] = 0; } return L; }
const forward = (L, b) => { const x = []; for (let i = 0; i < b.length; i++) { let v = b[i]; for (let k = 0; k < i; k++) v -= L[i][k] * x[k]; x.push(v / L[i][i]); } return x; };
function normals(seed) { let a = seed >>> 0; const u = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); }
// ---- what the figures of the kernel tutorials share: a little linear algebra, and a clipped group of lines
const solveWith = (L, b) => backward(L, forward(L, b));
const table = (a, b, k) => a.map((p) => b.map((q) => k(p, q)));
const plusRidge = (K, c) => K.map((r, i) => r.map((v, j) => (i === j ? v + c : v)));
const least = (P, y, c) => { const T = P[0].map((_, j) => P.map((r) => r[j])); return solveWith(cholesky(plusRidge(T.map((r) => T.map((q) => dotted(r, q))), c)), T.map((r) => dotted(r, y))); };   // ridge regression on the columns of P
const small = (v) => { if (v >= 0.0095) return num(v, 2); const [m, e] = Math.max(v, 1e-18).toExponential(0).split("e-"); return +e < 4 ? v.toFixed(+e) : `${m} × 10${[...e].map((d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("").replace(/^/, "⁻")}`; };
let clips = 0; const inside = (f, W, H, s) => { const id = `k${++clips}`; return `<clipPath id="${id}"><rect x="${f.L}" y="${f.T - 2}" width="${W - f.L - f.R}" height="${H - f.T - f.B + 4}"/></clipPath><g clip-path="url(#${id})">${s}</g>`; };
const plumb = (x, a, b, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${x.toFixed(1)}" x2="${x.toFixed(1)}" y1="${a.toFixed(1)}" y2="${b.toFixed(1)}" stroke="var(--${colour})" ${more}/>`;
const level = (f, W, y, colour = "ink", more = 'stroke-dasharray="4 3"') => `<line x1="${f.L}" x2="${W - f.R}" y1="${f.Y(y).toFixed(1)}" y2="${f.Y(y).toFixed(1)}" stroke="var(--${colour})" ${more}/>`;

// ---- kernel ridge regression with one column, solved here, and tables of errors over the two dials
const X0 = DATA.few.x, Y0 = DATA.few.y, M = X0.length, power = (v) => { const e = Math.round(Math.log10(v)); return e === 0 ? "1" : e === 1 ? "10" : e === 2 ? "100" : e === 3 ? "1,000" : e > -4 ? `${v.toFixed(-e)}` : `10⁻${"⁰¹²³⁴⁵⁶"[-e]}`; };
const average = (v) => v.reduce((a, b) => a + b, 0) / v.length, size = (v) => Math.sqrt(average(v.map((q) => q * q)));

// ---- the fit, live
function fit(box, alt) {
  const tools = make("div", box, "tools"), len = slider(tools, "Length", -1.7, 1, 0.1, -0.2, (v) => `${num(10 ** v, 10 ** v < 0.95 ? 2 : 1)} °C`), rid = slider(tools, "Ridge", -5, 2, 0.25, -1, (v) => small10(10 ** v)), buttons = make("div", box, "tools"); let bells = false, s;
  const m = average(Y0), z = Y0.map((v) => v - m), k = (a, b) => Math.exp(-0.5 * ((a - b) / 10 ** len.value) ** 2), xs = range(0.9, 5.1, 0.02);
  const solve = () => { const c = 10 ** rid.value, L = cholesky(plusRidge(table(X0, X0, k), c)), a = solveWith(L, z), inverse = X0.map((_, n) => solveWith(L, X0.map((_, j) => +(j === n)))[n]); s = { a, seen: size(a.map((v) => v * c)), out: size(a.map((v, n) => v / inverse[n])), free: M - c * inverse.reduce((p, q) => p + q, 0) }; s.line = xs.map((x) => m + dotted(a, X0.map((q) => k(x, q)))); };
  const p = plot(box, alt, (W) => { const f = frame(W, 300, [0.9, 5.1], [0, 14], { yticks: [0, 5, 10], xticks: [1, 2, 3, 4, 5].map((v) => [v, `${v}`]), x: "how much warmer 11.2 µm is than 12.3 µm, °C", y: "how much too cold the satellite is, °C" }); return [300, f.s + level(f, W, m, "muted") + inside(f, W, 300, (bells ? X0.map((q, n) => line(path(xs.map(f.X), xs.map((x) => f.Y(clamp(m + s.a[n] * k(x, q), -20, 40)))), "f2", 0.9, 'opacity=".45"')).join("") : "") + line(path(xs.map(f.X), s.line.map((v) => f.Y(clamp(v, -20, 40)))), "f4", 2.6)) + X0.map((x, n) => dot(f.X(x), f.Y(Y0[n]), "ink", 3)).join("")]; });
  key(box, [["ink", `${M} pixels with a buoy`, "dot"], ["f4", "the fit"], ["muted", "the mean"], ["f2", "one bell for each pixel"]]); const out = quiet(box);
  const go = () => { solve(); p.redraw(); say(out, "Error on the pixels it has seen: ", [`${num(s.seen, 2)} °C`], ". On a pixel that was left out: ", [`${s.out > 99 ? "more than 99" : num(s.out, 2)} °C`], `. The fit uses ${num(s.free, 1)} of its ${M} free numbers.`); };
  choose(buttons, [["0", "The fit"], ["1", "The fit and its bells"]], "0", (v) => { bells = v === "1"; go(); })(); for (const t of [len, rid]) t.input.oninput = () => { t.put(); go(); };
}
const small10 = (v) => (v >= 0.95 ? num(v, v < 9.5 ? 1 : 0) : v >= 0.0095 ? num(v, v < 0.095 ? 3 : 2) : v.toExponential(0).replace(/e-(\d+)/, (_, e) => ` × 10⁻${"⁰¹²³⁴⁵⁶⁷⁸⁹"[e]}`));

// ---- the errors over both dials
function both(box, alt) {
  const T = { seen: [DATA.seen, "On the pixels it has seen"], one_out: [DATA.one_out, "On a pixel left out"], days: [DATA.days, "On a day left out"] }, L = DATA.lengths, R = DATA.ridges, tools = make("div", box, "tools"); let id = "seen", near = null, f;
  const H = 34 * L.length + 56, shade = (v) => mix(rgb("f4"), rgb("paper"), clamp((v - 0.55) / 1.3, 0, 1)), p = plot(box, alt, (W) => { const left = 40, w = (W - left - 6) / R.length; f = { left, w }; const best = [].concat(...T[id][0].map((r, i) => r.map((v, j) => [v, i, j]))).reduce((a, b) => (b[0] < a[0] ? b : a)); return [H, text(0, 11, "length, in standard deviations", "start") + T[id][0].map((r, i) => text(left - 6, 18 + 34 * (L.length - 1 - i) + 21, L[i] < 1 ? `${L[i]}` : count(L[i]), "end") + r.map((v, j) => { const x = left + j * w, y = 18 + 34 * (L.length - 1 - i), on = near && near[0] === i && near[1] === j, c = shade(v); return `<rect x="${x.toFixed(1)}" y="${y}" width="${(w - 1).toFixed(1)}" height="33" fill="rgb(${c})" ${on ? 'stroke="var(--ink)" stroke-width="2"' : i === best[1] && j === best[2] ? 'stroke="var(--f1)" stroke-width="3"' : ""}/>` + (w > 34 ? `<text x="${(x + w / 2).toFixed(1)}" y="${y + 21}" text-anchor="middle" style="fill:rgb(${c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11 > 135 ? "14,30,40" : "255,255,255"})">${num(v, 2)}</text>` : ""); }).join("")).join("") + R.map((v, j) => (w > 34 || j % 3 === 0 ? text(left + (j + 0.5) * w, H - 22, power(v)) : "")).join("") + text((left + W) / 2, H - 4, "ridge")]; }), out = quiet(box);
  const tell = () => { p.redraw(); if (near) { const [i, j] = near; say(out, `Length ${L[i]}, ridge ${power(R[j])}: `, [`${num(DATA.seen[i][j], 2)} °C`], " on the seen pixels, ", [`${num(DATA.one_out[i][j], 2)} °C`], " on one left out, ", [`${num(DATA.days[i][j], 2)} °C`], ` on a day left out. It uses ${num(DATA.free[i][j], 0)} free numbers.`); } else say(out, "The best cell has an orange frame. Point at a cell to read all three errors."); };
  hover(p.svg, (x, y) => { const j = Math.floor((x - f.left) / f.w), i = L.length - 1 - Math.floor((y - 18) / 34), q = i >= 0 && i < L.length && j >= 0 && j < R.length ? [i, j] : null; if (`${q}` !== `${near}`) { near = q; tell(); } }, () => { near = null; tell(); }); choose(tools, Object.entries(T).map(([k, v]) => [k, v[1]]), id, (k) => { id = k; tell(); })();
}

// ---- what the ridge keeps of each pattern
function keeps(box, alt) {
  const tools = make("div", box, "tools"), len = slider(tools, "Length", 0, DATA.lengths.length - 1, 1, 4, (v) => `${DATA.lengths[v]}`), rid = slider(tools, "Ridge", -6, 3, 1, -2, (v) => power(10 ** v)), SHOW = 60;
  const p = plot(box, alt, (W) => { const g = DATA.values[len.value], c = 10 ** rid.value, f = frame(W, 220, [0.2, SHOW + 0.8], [0, 1], { left: 44, yticks: [], xticks: [1, 10, 20, 30, 40, 50, 60].map((v) => [v, `${v}`]), x: "pattern, from the smoothest to the roughest", y: "how much of the pattern is kept" }), w = Math.max(1.5, (f.X(1) - f.X(0)) * 0.7); return [220, f.s + [0, 0.5, 1].map((v) => level(f, W, v, "rule", "") + text(f.L - 6, f.Y(v) + 4, `${100 * v} %`, "end")).join("") + range(0, SHOW - 1, 1).map((n) => { const v = g[n] / (g[n] + c); return `<rect x="${(f.X(n + 1) - w / 2).toFixed(1)}" y="${f.Y(v).toFixed(1)}" width="${w.toFixed(1)}" height="${(f.Y(0) - f.Y(v)).toFixed(1)}" fill="var(--f4)"/>`; }).join("")]; }), out = quiet(box);
  const go = () => { p.redraw(); const i = len.value, j = DATA.ridges.findIndex((r) => Math.abs(Math.log10(r) - rid.value) < 0.01); say(out, "All bars together, also the ones that don't fit here: ", [`${num(DATA.free[i][j], 0)} free numbers`], `. The error on a day left out is ${num(DATA.days[i][j], 2)} °C.`); }; for (const t of [len, rid]) t.input.oninput = () => { t.put(); go(); }; go();
}

// ---- guess the edge of the disk from its middle
function beyond(box, alt) {
  const E = DATA.edges, x = E.slice(1).map((v, i) => (v + E[i]) / 2), B = DATA.beyond, WHO = { line: ["f1", "a straight line"], short: ["f4", "RBF, length 2"], bell: ["f3", "RBF, length 16"], both: ["f2", "line + RBF, length 2"] };
  const p = plot(box, alt, (W) => { const f = frame(W, 280, [12, 69], [-2.6, 3], { yticks: [-2, -1, 0, 1, 2], xticks: [20, 30, 40, 50, 60].map((v) => [v, `${v}°`]), x: "slant of the view", y: "mean of guess minus buoy, °C" }); return [280, f.s + `<rect x="${f.X(DATA.far.slant)}" y="${f.T}" width="${W - f.R - f.X(DATA.far.slant)}" height="${280 - f.T - f.B}" fill="var(--panel)" opacity=".6"/>` + text(f.X(DATA.far.slant) + 5, f.T + 12, "never seen", "start") + level(f, W, 0) + Object.entries(WHO).map(([k, [c]]) => line(path(x.map(f.X), B[k].bins.map((v) => f.Y(v))), c, 2.4) + x.map((v, i) => dot(f.X(v), f.Y(B[k].bins[i]), c, 3)).join("")).join("")]; });
  key(box, Object.values(WHO)); const out = quiet(box); say(out, `Error above ${DATA.far.slant}°: line ${num(B.line.edge, 1)}, `, [`RBF with length 2 ${num(B.short.edge, 1)} °C`], `, RBF with length 16 ${num(B.bell.edge, 1)}, line + RBF ${num(B.both.edge, 1)} °C.`);
}

// ---- how many pixels
function enough(box, alt) {
  const S = DATA.sizes, log = Math.log10, p = plot(box, alt, (W) => { const f = frame(W, 250, [1.6, 3.4], [0.64, 0.84], { yticks: [0.65, 0.7, 0.75, 0.8], digits: 2, xticks: S.map((s) => [log(s.many), count(s.many)]), x: "pixels to learn from", y: "error on a day left out, °C" }); return [250, f.s + [["line", "f1", -3], ["bell", "f4", 3]].map(([k, c, by]) => line(path(S.map((s) => f.X(log(s.many)) + by), S.map((s) => f.Y(average(s[k])))), c, 2.2) + S.map((s) => s[k].map((v) => dot(f.X(log(s.many)) + by, f.Y(v), c, 3)).join("")).join("")).join("")]; });
  key(box, [["f1", "a straight line"], ["f4", "kernel ridge, length 16"]]); const out = quiet(box), a = S[0], b = S.at(-1); say(out, `With ${a.many} pixels: line ${num(average(a.line), 2)}, kernel `, [`${num(average(a.bell), 2)} °C`], `. With ${count(b.many)}: line ${num(average(b.line), 2)}, kernel `, [`${num(average(b.bell), 2)} °C`], ". A dot is one draw of pixels.");
}

const FIGURES = { fit, both, keeps, beyond, enough };

export default {
  async render({ model, el }) {
    if (!document.getElementById("gp-colours")) document.head.append(Object.assign(document.createElement("style"), { id: "gp-colours", textContent: COLOURS }));
    const style = el.querySelector("link");   // the plots measure themselves, so wait for their styles
    if (style && !style.sheet) await new Promise((go) => { style.onload = style.onerror = go; });
    const box = make("div", el, "fig"), alt = model.get("alt") || "";
    box.setAttribute("role", "group"); box.setAttribute("aria-label", alt);
    box.style.minHeight = "22rem";   // hold the place until the figure is drawn
    new IntersectionObserver((list, me) => { if (list.some((e) => e.isIntersecting)) { me.disconnect(); box.style.minHeight = ""; FIGURES[model.get("figure")](box, alt, model.get("solved")); } }, { rootMargin: "900px" }).observe(box);
  },
};
