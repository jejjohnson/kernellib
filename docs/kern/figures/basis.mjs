// The figures of 'kern_basis.md': written by geobench's reports/kern-three-patterns/draw.py.
const DATA = JSON.parse(`{"sea":{"x":[-1.89955,-1.79543,-1.68541,-1.65564,-1.54269,-1.44442,-1.36832,-1.32643,-1.2266,-1.06233,-0.92687,-0.90487,-0.85599,-0.78885,-0.72438,-0.63152,-0.55469,-0.4779,-0.34933,-0.31104,0.08085,0.1436,0.23948,0.28588,0.39793,0.46039,0.55351,0.66936,0.72871,0.7952,0.93195,1.06126,1.14005,1.24061,1.32011,1.39117,1.49282,1.57628,1.66032,1.74793,1.83277,1.91485,1.9451,2.05474,2.15295,2.21083,2.25995,2.37697,2.48165,2.54738,2.62961,2.70392,2.92577,3.12541,3.19781,3.26747,3.36633,3.4702,3.52151,3.71925,3.80718,3.91375,3.95483,4.24785,4.4941,4.57355,4.66384,4.72129,4.82259,4.90201,4.954,5.43819,5.5016,5.58646,5.81648,5.89885,5.96688,6.10385,6.18065,6.25202,6.34469,6.44039,6.49515,6.6954,6.79369,6.84575,6.94703,7.16652,7.25639,7.36607,7.41267,7.48108,7.54126,7.66963,7.76268,7.84495,7.95206],"y":[13.707,13.263,14.359,14.744,17.796,23.696,23.766,21.559,17.609,13.942,13.325,13.195,12.924,13.124,13.5,16.468,21.031,22.875,24.594,23.212,13.128,12.946,13.154,13.244,17.559,21.516,19.481,23.001,19.499,19.359,14.591,13.56,13.112,13.955,14.356,16.431,21.733,19.981,23.517,18.746,18.961,16.08,14.72,12.98,13.077,13.747,13.442,16.873,19.191,22.786,22.077,21.568,15.249,12.827,13.36,13.104,17.522,20.062,20.955,22.372,18.476,15.966,15.893,13.15,19.005,23.174,19.665,21.654,18.126,15.623,14.779,18.495,20.688,19.133,18.813,14.578,13.058,13.074,12.913,13.405,16.801,17.84,21.557,21.025,18.717,17.626,14.718,13.311,13.254,15.921,18.074,19.952,20.567,19.896,19.06,17.888,14.253],"fitted":43},"patterns":{"depth":[10.0,20.0,30.0,50.0,75.0,100.0,150.0,200.0,300.0,400.0],"mean":[17.2312,15.3074,14.1159,13.4206,13.2404,13.2276,13.279,13.3243,13.3745,13.3841],"shape":[[0.881231,0.450816,0.14134,0.013672,0.003433,0.00167,0.00048,0.003932,0.000907,-0.001015],[0.458077,-0.747999,-0.454747,-0.149336,-0.036335,-0.014119,-0.005811,0.002368,-0.002004,0.001924],[0.11544,-0.463275,0.704646,0.473113,0.195375,0.076738,0.044779,0.05957,0.0363,0.027509],[0.007744,-0.145317,0.489574,-0.572345,-0.576123,-0.249413,-0.082848,-0.05274,-0.082525,-0.031314],[-0.01264,0.003138,0.080505,-0.365496,0.105908,0.307057,0.417994,0.530252,0.483267,0.254616],[0.002683,0.036172,-0.173876,0.53891,-0.702798,-0.169662,0.205608,0.274708,0.167852,0.096975],[0.006352,-0.011423,0.014703,0.012781,-0.206403,0.432817,0.442646,-0.732322,0.117701,0.153075],[-0.000648,-0.002707,0.005009,-0.02908,-0.047289,0.224101,0.503972,0.241374,-0.554173,-0.572108],[0.0,-0.002866,0.000777,0.032288,-0.279803,0.747045,-0.568845,0.151268,0.003866,-0.126891],[-0.001749,0.007529,-0.007982,-0.005803,-0.017573,0.114045,0.024391,0.139923,-0.639664,0.746448]],"variance":[19.320955350539016,1.8039224609685287,0.3042932630192215,0.08574032968808634,0.029525390098522127,0.018846836392815255,0.004651732706339496,0.003850801521363422,0.0020047660903952163,0.0007891831381361033],"share":[0.8955425898581435,0.9791559186656118,0.9932601682690361,0.9972343049258975,0.9986028316801744,0.9994763984561249,0.9996920101937219,0.9998704980948068,0.9999634206953759,1.0000000000000002],"rbf":[1.8,0.94,0.075],"seen":[10,50],"cruises":[{"year":2.153,"v":[13.077,13.066,13.065,13.029,13.017,12.998,13.152,13.457,13.449,13.399]},{"year":2.2108,"v":[13.747,13.74,13.373,13.018,12.994,13.048,13.2,13.282,13.404,13.421]},{"year":2.2599,"v":[13.442,13.41,13.405,13.265,13.015,13.005,13.334,13.512,13.483,13.488]},{"year":2.377,"v":[16.873,15.142,14.132,13.33,13.153,13.263,13.459,13.515,13.557,13.542]},{"year":2.4817,"v":[19.191,17.759,14.315,13.351,13.219,13.486,13.284,13.578,13.397,13.434]},{"year":2.5474,"v":[22.786,17.697,15.052,13.567,13.281,13.245,13.273,13.38,13.442,13.424]},{"year":2.6296,"v":[22.077,14.654,13.629,13.222,13.204,13.249,13.43,13.42,13.409,13.407]},{"year":2.7039,"v":[21.568,21.171,15.646,13.553,13.265,13.261,13.379,13.409,13.43,13.397]},{"year":2.9258,"v":[15.249,15.242,15.224,15.124,14.054,13.78,13.453,13.548,13.446,13.47]},{"year":3.1254,"v":[12.827,12.821,12.817,12.816,12.835,12.857,12.868,13.04,13.578,13.464]},{"year":3.1978,"v":[13.36,13.306,12.996,13.035,12.838,13.124,13.419,13.228,13.036,13.39]},{"year":3.2675,"v":[13.104,13.071,13.062,13.058,13.062,13.069,13.13,13.206,13.52,13.524]},{"year":3.3663,"v":[17.522,15.849,13.767,13.19,13.124,13.215,13.461,13.438,13.466,13.437]},{"year":3.4702,"v":[20.062,16.38,14.664,13.325,13.235,13.226,13.262,13.344,13.481,13.433]},{"year":3.5215,"v":[20.955,16.303,14.216,13.311,13.22,13.254,13.299,13.389,13.462,13.466]},{"year":3.7193,"v":[22.372,21.387,18.851,14.281,13.328,13.302,13.384,13.402,13.467,13.548]},{"year":3.8072,"v":[18.476,18.478,18.464,14.728,13.733,13.582,13.33,13.359,13.532,13.569]},{"year":3.9138,"v":[15.966,15.763,15.479,14.024,13.825,13.495,13.396,13.436,13.589,13.562]},{"year":3.9548,"v":[15.893,15.655,15.291,14.372,13.88,13.583,13.649,13.417,13.522,13.548]},{"year":4.4941,"v":[19.005,15.189,14.269,13.282,13.244,13.34,13.379,13.5,13.533,13.49]},{"year":4.5736,"v":[23.174,15.747,14.127,13.319,13.206,13.217,13.345,13.4,13.513,13.494]},{"year":4.6638,"v":[19.665,14.894,13.536,13.29,13.294,13.309,13.354,13.398,13.515,13.464]},{"year":4.7213,"v":[21.654,21.077,17.491,13.882,13.293,13.294,13.334,13.413,13.486,13.48]},{"year":4.8226,"v":[18.126,18.031,16.56,13.527,13.301,13.315,13.307,13.355,13.483,13.502]},{"year":4.902,"v":[15.623,15.563,15.379,13.381,13.283,13.305,13.395,13.352,13.435,13.467]},{"year":4.954,"v":[14.779,14.771,14.762,14.58,14.118,13.504,13.298,13.348,13.363,13.48]},{"year":5.4382,"v":[18.495,17.375,15.921,13.719,13.29,13.256,13.207,13.274,13.286,13.286]},{"year":5.5016,"v":[20.688,14.268,13.458,13.363,13.274,13.22,13.204,13.294,13.274,13.25]},{"year":5.5865,"v":[19.133,14.889,13.937,13.333,13.231,13.199,13.201,13.251,13.314,13.29]},{"year":5.8165,"v":[18.813,18.623,17.453,14.195,13.335,13.3,13.303,13.309,13.446,13.396]},{"year":5.8988,"v":[14.578,14.577,14.504,13.316,13.259,13.29,13.311,13.432,13.452,13.328]},{"year":5.9669,"v":[13.058,13.065,13.059,13.046,13.058,13.077,13.066,13.217,13.209,13.431]},{"year":6.1039,"v":[13.074,13.068,13.064,13.064,13.063,13.063,13.066,13.07,13.076,13.08]},{"year":6.1807,"v":[12.913,13.062,13.062,13.059,13.056,13.053,13.058,13.061,13.049,13.025]},{"year":6.252,"v":[13.405,13.323,13.23,13.194,13.213,13.217,13.169,13.079,13.012,13.006]},{"year":6.3447,"v":[16.801,16.787,15.314,14.283,14.495,13.222,13.19,13.124,13.05,12.977]},{"year":6.4404,"v":[17.84,16.568,14.06,13.408,13.585,13.619,13.588,13.519,13.424,13.4]},{"year":6.4951,"v":[21.557,17.511,15.504,13.457,13.247,13.239,13.242,13.238,13.158,13.078]},{"year":6.7937,"v":[18.717,18.712,18.393,13.554,13.263,13.314,13.304,13.29,13.32,13.178]},{"year":6.8458,"v":[17.626,16.69,16.346,14.065,13.299,13.346,13.32,13.3,13.368,13.222]},{"year":6.947,"v":[14.718,14.576,14.23,13.31,13.272,13.302,13.312,13.346,13.306,13.224]},{"year":7.1665,"v":[13.311,13.267,13.27,13.124,13.086,13.129,13.375,13.533,13.622,13.542]},{"year":7.2564,"v":[13.254,13.235,13.228,13.166,13.176,13.178,13.248,13.278,13.416,13.473]},{"year":7.3661,"v":[15.921,14.056,13.465,13.333,13.265,13.248,13.187,13.183,13.398,13.352]},{"year":7.4127,"v":[18.074,14.904,13.319,13.305,13.196,13.214,13.231,13.481,13.398,13.33]},{"year":7.4811,"v":[19.952,15.465,13.932,13.229,13.246,13.222,13.307,13.392,13.39,13.347]},{"year":7.5413,"v":[20.567,18.846,15.145,13.364,13.269,13.239,13.265,13.289,13.352,13.375]},{"year":7.6696,"v":[19.896,14.762,13.654,13.224,13.19,13.241,13.283,13.322,13.333,13.273]},{"year":7.7627,"v":[19.06,18.58,15.108,13.486,13.251,13.246,13.28,13.326,13.407,13.342]},{"year":7.845,"v":[17.888,17.856,17.823,15.494,14.071,13.487,13.278,13.289,13.369,13.362]},{"year":7.9521,"v":[14.253,14.196,14.189,13.795,13.462,13.346,13.532,13.298,13.317,13.383]}],"first":17}}`);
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

// ---- the four pictures that chapter 2 shows for every kernel: its curve, its matrix, three draws, and one ridge fit to the same cruises
const SEA = DATA.sea, XS = SEA.x, YS = SEA.y, FITTED = SEA.fitted, X0 = XS.slice(0, FITTED), Y0 = YS.slice(0, FITTED), XL = XS.slice(FITTED), YL = YS.slice(FITTED);   // years since 2000, °C; the first 43 cruises are fitted
const MIDDLE = Y0.reduce((a, b) => a + b, 0) / FITTED, DEGREE = "temperature at 10 m, °C";
const rootMean = (v) => Math.sqrt(v.reduce((t, e) => t + e * e, 0) / v.length);
const yearly = (a, b, by = 1) => range(a, b, by).map((v) => [v, `${2000 + v}`]);
const span = (years) => (years < 0.95 ? `${count(years * 365.25)} days` : `${num(years, 1)} years`);
// ridge regression around the mean with a kernel of size one; `ratio` is (noise / size)²
function ridge(k, ratio, x = X0, y = Y0) {
  const n = x.length, mean = y.reduce((a, b) => a + b, 0) / n, L = cholesky(plusRidge(table(x, x, k), ratio)), alpha = solveWith(L, y.map((v) => v - mean)), at = (p) => { let t = mean; for (let i = 0; i < n; i++) t += alpha[i] * k(p, x[i]); return t; };
  const errors = () => { const G = x.map((_, i) => solveWith(L, x.map((_, j) => +(i === j)))), sum = y.reduce((a, b) => a + b, 0); return G.map((r, i) => (dotted(r, y) - ((sum - y[i]) / (n - 1)) * r.reduce((a, b) => a + b, 0)) / r[i]); };   // each reading guessed from the others
  return { at, errors, alpha };
}
// three functions drawn from the kernel on the points `xs`
function draws(k, xs, seed) { const biggest = Math.max(...xs.map((v) => k(v, v))), L = cholesky(plusRidge(table(xs, xs, k), 1e-6 * biggest)); return [0, 1, 2].map((q) => { const e = normals(seed * 97 + q), z = xs.map(() => e()); return xs.map((_, i) => { let t = 0; for (let j = 0; j <= i; j++) t += L[i][j] * z[j]; return t; }); }); }
const cruiseDots = (f, later = true) => X0.map((x, n) => dot(f.X(x), f.Y(Y0[n]), "ink", 3)).join("") + (later ? XL.map((x, n) => `<circle cx="${f.X(x).toFixed(1)}" cy="${f.Y(YL[n]).toFixed(1)}" r="2.8" fill="var(--paper)" stroke="var(--muted)" stroke-width="1.3"/>`).join("") : "");
const DRAWN = range(-2, 3, 0.025), CURVE = range(-2, 8, 0.02), NEARBY = range(-2, 3, 0.01);
/* `kernels`: { id: { word, k: (a, b, set) => value, set: { ell, ratio, … } } }. `sliders`: which settings can be moved, as { name: [words, low, high, step, show, from the slider to the setting, and back] }.
   `keep`: settings stay when another kernel is chosen. `more(f, set, t0)`: extra lines on the curve. `settle(set)`: computes settings from other settings. */
function recipe(box, alt, { kernels, sliders, size = 4, keep = false, more, tell, settle = () => {} }) {
  const ids = Object.keys(kernels), tools = make("div", box, "tools"); let id = ids[0], set = { size, ...kernels[id].set }, day = 0.5, seed = 1;
  const k = (a, b) => kernels[id].k(a, b, set), levers = {};
  const pictures = make("div", box), [a, b] = halves(pictures, ["The kernel: how alike is each day to one day?", `Its matrix: the ${FITTED} cruises`]), [c, d] = halves(pictures, ["Three curves drawn from it", "One ridge fit"]);
  const curve = plot(a, `${alt} The kernel as a curve`, (W) => {
    const v = NEARBY.map((x) => k(day, x)), top = Math.max(1, ...v), low = Math.min(0, ...v), f = (curve.f = frame(W, 220, [-2, 3], [low - 0.04 * (top - low), 1.06 * top], { yticks: top > 2 ? [0, Math.round(top / 2), Math.round(top)] : [0, 0.5, 1], digits: top > 2 ? 0 : 1, xticks: yearly(-2, 3), x: " ", y: "similarity" }));
    return [220, f.s + plumb(f.X(day), f.Y(low), f.T, "f1") + (more ? more(f, set, day) : "") + line(path(NEARBY.map(f.X), v.map(f.Y)), "f4", 2.4) + dot(f.X(day), f.Y(k(day, day)), "f1", 4)];
  });
  const sheet = make("canvas", b); sheet.setAttribute("role", "img"); sheet.setAttribute("aria-label", `${alt} The kernel matrix`); sheet.style.cssText = "display:block;width:100%;max-width:220px;image-rendering:pixelated;margin-top:.6rem"; sheet.width = sheet.height = FITTED;
  const matrix = () => { const K = table(X0, X0, k), top = Math.max(...K.map((r) => Math.max(...r.map(Math.abs)))), g = sheet.getContext("2d"), im = g.createImageData(FITTED, FITTED), zero = rgb("panel"), hi = rgb("f4"), lo = rgb("f1"); K.forEach((r, i) => r.forEach((v, j) => im.data.set([...mix(zero, v < 0 ? lo : hi, Math.abs(v) / top), 255], 4 * (i * FITTED + j)))); g.putImageData(im, 0, 0); };
  make("div", b, "say", `First cruise at the top left, last at the bottom right.`);
  const sample = plot(c, `${alt} Three functions drawn from the kernel`, (W) => { const all = draws(k, DRAWN, seed), top = set.size * Math.max(2.6, ...all.flat().map(Math.abs)), f = frame(W, 220, [-2, 3], [-top, top], { yticks: [-1, 0, 1].map((v) => v * Number((0.7 * top).toPrecision(1))), xticks: yearly(-2, 3), x: " ", y: "°C around the mean" }); return [220, f.s + all.map((v, q) => line(path(DRAWN.map(f.X), v.map((u) => f.Y(set.size * u))), ["f4", "f2", "f3"][q], 1.6)).join("")]; });
  const fitted = plot(d, `${alt} The ridge fit to the cruises`, (W) => { const r = ridge(k, set.ratio), f = frame(W, 220, [-2, 8], [8, 30], { yticks: [10, 15, 20, 25], xticks: yearly(-2, 8, 2), x: " ", y: DEGREE }); return [220, f.s + inside(f, W, 220, line(path(CURVE.map(f.X), CURVE.map((x) => clamp(f.Y(r.at(x)), -400, 800))), "f4", 2)) + cruiseDots(f)]; });
  key(box, [["f4", "the kernel, and its fit"], ["ink", "cruises 1998 to 2001, fitted", "dot"], ["muted", "later cruises, hidden", "dot"]]);
  const out = quiet(box);
  const go = () => { settle(set); matrix(); curve.redraw(); sample.redraw(); fitted.redraw(); const r = ridge(k, set.ratio), left = rootMean(r.errors()), off = rootMean(XL.map((x, n) => r.at(x) - YL[n])); say(out, `${kernels[id].word}: `, ...(tell ? tell(id, set) : []), "each fitted cruise from the others ", [`${num(left, 2)} °C`], ", the later cruises ", [`${num(off, 2)} °C`], "."); };
  const pick = (q) => { const old = set; id = q; set = { size, ...kernels[id].set }; if (keep) for (const n of ["ell", "ratio", "size"]) if (n in old) set[n] = old[n]; for (const [n, l] of Object.entries(levers)) l.value = sliders[n][6](set[n], set); go(); };
  const first = ids.length > 1 ? choose(tools, ids.map((q) => [q, kernels[q].word]), id, pick) : go;
  for (const [n, [words, low, high, step, show, there, back]] of Object.entries(sliders)) { levers[n] = slider(tools, words, low, high, step, back(set[n], set), (v) => show(there(v, set), set)); levers[n].input.oninput = () => { set[n] = there(levers[n].value, set); Object.values(levers).forEach((l) => l.put()); go(); }; }
  const again = button(tools, "Draw again", () => { seed++; sample.redraw(); }); again.setAttribute("aria-label", "Draw three other curves");
  hover(curve.svg, (x) => { day = clamp(curve.f.back(x), -2, 3); curve.redraw(); }, () => { day = 0.5; curve.redraw(); });
  first(); onTheme(matrix);
}
// the usual sliders: a length on a log scale, and the noise in °C next to a kernel of `size` °C
const LENGTH = ["Length", -1.7, 0.7, 0.05, span, (v) => 10 ** v, Math.log10], NOISE = ["Noise", 0.05, 3, 0.05, (r, s) => `${num(s.size * Math.sqrt(r), 2)} °C`, (v, s) => (v / s.size) ** 2, (r, s) => s.size * Math.sqrt(r)];

// ---- waves of a year as features. `bessel(j, z)`: exp(-z) I_j(z), the weights of the periodic kernel
const bessel = (j, z) => { let s = 0; for (let i = 0; i < 400; i++) { const a = (Math.PI * (i + 0.5)) / 400; s += Math.exp(z * (Math.cos(a) - 1)) * Math.cos(j * a); } return s / 400; };
const waved = (d, q) => { let s = 0; for (let j = 0; j < q.length; j++) s += q[j] * Math.cos(2 * Math.PI * j * d); return s; };
const yearRound = (d, ell) => Math.exp(-2 * (Math.sin(Math.PI * d) / ell) ** 2), bell = (d, ell) => Math.exp(-0.5 * (d / ell) ** 2);
function weights(box, alt) {
  const set = { K: 3, ell: 0.5, ratio: 0.1 }, both = (a, b, s) => waved(a - b, s.q), flat = (K) => range(0, K, 1).map(() => 1 / (K + 1));
  recipe(box, alt, {
    size: 3, keep: true, kernels: { bessel: { word: "The right weights", k: both, set }, equal: { word: "Equal weights", k: both, set: { ...set, equal: true } }, target: { word: "The periodic kernel itself", k: (a, b, s) => yearRound(a - b, s.ell), set } },
    sliders: { K: ["Waves", 1, 12, 1, (v) => `${v}, so ${2 * v + 1} features`, (v) => v, (v) => v], ell: ["Length", -0.7, 0.4, 0.05, (v) => num(v, 2), (v) => 10 ** v, Math.log10], ratio: NOISE },
    settle: (s) => { s.K = Math.round(s.K); s.q = s.equal ? flat(s.K) : range(0, s.K, 1).map((j) => (j ? 2 : 1) * bessel(j, 1 / s.ell ** 2)); },
    more: (f, s, t) => line(path(NEARBY.map(f.X), NEARBY.map((x) => f.Y(yearRound(x - t, s.ell)))), "muted", 1.4, 'stroke-dasharray="4 3"'),
  });
}

// ---- sines on a box from -half to half. The data are between -1 and 1
const spectrumOf = (w, ell) => Math.sqrt(2 * Math.PI) * ell * Math.exp(-0.5 * (w * ell) ** 2);
function edge(box, alt) {
  const ELL = 0.2, tools = make("div", box, "tools"), M = slider(tools, "Sines", 2, 60, 1, 25, (v) => `${v}`), H = slider(tools, "The box ends at", 1, 2, 0.05, 1, (v) => `±${num(v, 2)}`), xs = range(-2, 2, 0.01), [a, b] = halves(box, ["The kernel around one place", "The similarity of each place to itself"]); let t = 0.8;
  const pair = (x, y) => { const h = H.value; let s = 0; for (let j = 1; j <= M.value; j++) { const w = (Math.PI * j) / (2 * h); s += (spectrumOf(w, ELL) / h) * Math.sin(w * (x + h)) * Math.sin(w * (y + h)); } return s; }, within = () => xs.filter((x) => Math.abs(x) <= H.value + 1e-9), wall = (f) => [-H.value, H.value].map((x) => plumb(f.X(x), f.Y(-0.25), f.T, "f1", "")).join("") + `<rect x="${f.X(-1).toFixed(1)}" width="${(f.X(1) - f.X(-1)).toFixed(1)}" y="${f.T}" height="${(f.Y(-0.25) - f.T).toFixed(1)}" fill="var(--muted)" opacity="0.1"/>`;
  const draw = (g, exact, hold) => (W) => { const f = (hold.f = frame(W, 230, [-2, 2], [-0.25, 1.25], { yticks: [0, 0.5, 1], digits: 1, xticks: [-2, -1, 0, 1, 2].map((v) => [v, num(v, 0)]), x: "x", y: "similarity" })), q = within(); return [230, f.s + wall(f) + line(path(xs.map(f.X), xs.map((x) => f.Y(exact(x)))), "muted", 1.4, 'stroke-dasharray="4 3"') + line(path(q.map(f.X), q.map((x) => f.Y(clamp(g(x), -0.25, 1.25)))), "f4", 2.4)]; };
  const one = plot(a, alt, (W) => { const h = draw((x) => pair(t, x), (x) => bell(x - t, ELL), around)(W); return [h[0], h[1] + dot(around.f.X(t), around.f.Y(clamp(pair(t, t), -0.25, 1.25)), "f1", 4)]; }), two = plot(b, "The similarity of each place to itself: one in the middle, and zero at the wall", draw((x) => pair(x, x), () => 1, {}));
  key(box, [["f4", "from the sines"], ["muted", "the RBF that we want"], ["f1", "the ends of the box"], ["muted", "where the data are", "band"]]); const out = quiet(box);
  const go = () => { one.redraw(); two.redraw(); const at_ = range(-1, 1, 0.1), worst = Math.max(...at_.flatMap((x) => at_.map((y) => Math.abs(pair(x, y) - bell(x - y, ELL))))); say(out, "Between −1 and 1 the kernel is wrong by at most ", [worst < 0.0005 ? "less than 0.001" : num(worst, 3)], "."); };
  M.input.oninput = () => { M.put(); go(); }; H.input.oninput = () => { H.put(); go(); }; hover(one.svg, (x) => { t = clamp(around.f.back(x), -1, 1); one.redraw(); }, () => { t = 0.8; one.redraw(); }); go();
}
const around = {};

// ---- Legendre polynomials, and the weights that make them an RBF
function project(box, alt) {
  const tools = make("div", box, "tools"), M = slider(tools, "Polynomials", 1, 30, 1, 12, (v) => `${v}`), L = slider(tools, "Length of the RBF", 0.1, 1, 0.05, 0.2, (v) => num(v, 2)), n = 160, turns = range(0, n - 1, 1).map((i) => (Math.PI * (i + 0.5)) / n), nodes = turns.map(Math.cos), xs = range(-1, 1, 0.01);
  // Fejér's rule: exact for the products of these polynomials
  const share = turns.map((a) => (2 / n) * (1 - 2 * range(1, n / 2, 1).reduce((s, j) => s + Math.cos(2 * j * a) / (4 * j * j - 1), 0)));
  const poly = (x, m) => { const p = [1, x]; for (let k = 1; k < m - 1; k++) p.push(((2 * k + 1) * x * p[k] - k * p[k - 1]) / (k + 1)); return p.slice(0, m).map((v, k) => v * Math.sqrt(k + 0.5)); };
  const [a, b] = halves(box, ["The weights S", "The kernel around x = 0.4"]); let S, only = false; const sheet = make("canvas", a); sheet.setAttribute("role", "img"); sheet.setAttribute("aria-label", "The matrix of the weights"); sheet.style.cssText = "display:block;width:100%;max-width:230px;image-rendering:pixelated";
  const solve = () => { const m = M.value, P = nodes.map((x) => poly(x, m)), KP = nodes.map((x) => { const r = new Float64Array(m); nodes.forEach((y, j) => { const k = bell(x - y, L.value) * share[j]; for (let i = 0; i < m; i++) r[i] += k * P[j][i]; }); return r; }); S = range(0, m - 1, 1).map((i) => range(0, m - 1, 1).map((j) => { let s = 0; for (let q = 0; q < n; q++) s += P[q][i] * KP[q][j] * share[q]; return s; })); };
  const matrix = () => { const m = M.value, top = Math.max(...S.flat().map(Math.abs)); sheet.width = sheet.height = m; const g = sheet.getContext("2d"), im = g.createImageData(m, m), zero = rgb("panel"), hi = rgb("f2"), lo = rgb("f1"); S.forEach((r, i) => r.forEach((v, j) => im.data.set([...mix(zero, v < 0 ? lo : hi, only && i !== j ? 0 : Math.abs(v) / top), 255], 4 * (i * m + j)))); g.putImageData(im, 0, 0); };
  scale(a, "negative", "positive", (t) => (t < 0.5 ? mix(rgb("panel"), rgb("f1"), 1 - 2 * t) : mix(rgb("panel"), rgb("f2"), 2 * t - 1)));
  const curve = plot(b, alt, (W) => { const f = frame(W, 250, [-1, 1], [-0.5, 1.5], { yticks: [0, 0.5, 1], digits: 1, xticks: [-1, 0, 1].map((v) => [v, num(v, 0)]), x: "x", y: "similarity" }), at0 = poly(0.4, M.value), u = at0.map((_, j) => at0.reduce((s, v, i) => s + (only && i !== j ? 0 : v * S[i][j]), 0)); return [250, f.s + plumb(f.X(0.4), f.Y(-0.5), f.T, "f1") + line(path(xs.map(f.X), xs.map((x) => f.Y(bell(x - 0.4, L.value)))), "muted", 1.4, 'stroke-dasharray="4 3"') + inside(f, W, 250, line(path(xs.map(f.X), xs.map((x) => f.Y(clamp(dotted(poly(x, M.value), u), -3, 4)))), "f4", 2.4))]; });
  key(box, [["f4", "from the polynomials"], ["muted", "the RBF that we want"]]);
  const go = () => { solve(); matrix(); curve.redraw(); }; choose(tools, [["full", "All weights"], ["diagonal", "Only the diagonal"]], "full", (k) => { only = k === "diagonal"; go(); })(); M.input.oninput = () => { M.put(); go(); }; L.input.oninput = () => { L.put(); go(); }; onTheme(matrix);
}

// ---- patterns learned from the profiles of 42 cruises
const P = DATA.patterns, Z = P.depth, DEPTHS = [10, 20, 50, 100, 200, 400], INKS = ["f2", "f1", "f3"], twice = (z) => Math.log2(z / 10);
const downward = (W, H, [x0, x1], xticks, x) => { const f = frame(W, H, [x0, x1], [0, 1], { left: 40, yticks: [], xticks, x, y: " " }), Y = (z) => f.T + (twice(z) / twice(400)) * (H - f.T - f.B); f.s += DEPTHS.map((z) => `<line x1="${f.L}" x2="${W - f.R}" y1="${Y(z).toFixed(1)}" y2="${Y(z).toFixed(1)}" stroke="var(--rule)"/>` + text(f.L - 6, Y(z) + 4, z === 10 ? "10 m" : z, "end")).join(""); return { ...f, Y }; };
const patternKernel = (R) => { const noise = P.variance.slice(R).reduce((a, b) => a + b, 0) / (Z.length - R); return { noise, K: Z.map((_, i) => Z.map((_, j) => { let s = 0; for (let r = 0; r < R; r++) s += (P.variance[r] - noise) * P.shape[r][i] * P.shape[r][j]; return s; })) }; };
function modes(box, alt) {
  const tools = make("div", box, "tools"), R = slider(tools, "Patterns", 1, 5, 1, 3, (v) => `${v}`), [a, b] = halves(box, ["The three largest patterns", "The kernel that they make"]);
  const one = plot(a, alt, (W) => { const f = downward(W, 270, [-2, 5], [-2, 0, 2, 4].map((v) => [v, num(v, 0)]), "°C, for one standard deviation"); return [270, f.s + plumb(f.X(0), f.Y(400), f.T, "muted") + INKS.map((c, r) => { const sign = P.shape[r][0] < 0 ? -1 : 1, v = P.shape[r].map((s) => sign * s * Math.sqrt(P.variance[r])); return line(path(v.map(f.X), Z.map(f.Y)), c, r < R.value ? 2.4 : 1, r < R.value ? "" : 'opacity="0.35"') + v.map((x, i) => dot(f.X(x), f.Y(Z[i]), c, r < R.value ? 3 : 1.5)).join(""); }).join("")]; });
  key(a, INKS.map((c, r) => [c, ["first", "second", "third"][r]])); const sheet = make("canvas", b); sheet.width = sheet.height = Z.length; sheet.setAttribute("role", "img"); sheet.setAttribute("aria-label", "Correlation between each two of the ten depths"); sheet.style.cssText = "display:block;width:100%;max-width:230px;image-rendering:pixelated"; make("div", b, "say", "Correlation between each two depths: 10 m at the top left, 400 m at the bottom right."); scale(b, "−1", "1", (t) => (t < 0.5 ? mix(rgb("panel"), rgb("f1"), 1 - 2 * t) : mix(rgb("panel"), rgb("f4"), 2 * t - 1))); const out = quiet(box);
  const matrix = () => { const { K, noise } = patternKernel(R.value), g = sheet.getContext("2d"), n = Z.length, im = g.createImageData(n, n), zero = rgb("panel"); K.forEach((r, i) => r.forEach((v, j) => { const c = (v + (i === j ? noise : 0)) / Math.sqrt((K[i][i] + noise) * (K[j][j] + noise)); im.data.set([...mix(zero, rgb(c < 0 ? "f1" : "f4"), Math.abs(c)), 255], 4 * (i * n + j)); })); g.putImageData(im, 0, 0); };
  const go = () => { one.redraw(); matrix(); const { noise } = patternKernel(R.value); say(out, `${R.value} ${R.value > 1 ? "patterns hold" : "pattern holds"} `, [`${num(100 * P.share[R.value - 1], 1)} %`], " of the variance. What is left is noise of ", [`${num(Math.sqrt(noise), 2)} °C`], " at each depth."); }; R.input.oninput = () => { R.put(); go(); }; onTheme(matrix); go();
}
function fillIn(K, noise, seen, v) { const L = cholesky(seen.map((i) => seen.map((j) => K[i][j] + (i === j ? noise : 0)))), g = solveWith(L, seen.map((i) => v[i] - P.mean[i])); return Z.map((_, i) => P.mean[i] + seen.reduce((s, j, q) => s + K[i][j] * g[q], 0)); }
function profile(box, alt) {
  const SEEN = Z.flatMap((z, i) => (P.seen.includes(z) ? [i] : [])), [size, ell, noise] = P.rbf, wide = Z.map((a) => Z.map((b) => size ** 2 * bell(twice(a) - twice(b), ell))), off = (g, v) => g.flatMap((x, i) => (SEEN.includes(i) ? [] : [x - v[i]]));
  const tools = make("div", box, "tools"), which = slider(tools, "Cruise", 1, P.cruises.length, 1, P.first, (v) => new Date(Date.UTC(2000, 0, 1) + P.cruises[v - 1].year * 365.2422 * 864e5).toLocaleDateString("en-GB", { month: "long", year: "numeric", timeZone: "UTC" })), R = slider(tools, "Patterns", 1, 5, 1, 3, (v) => `${v}`);
  const ways = (v) => { const { K, noise: n } = patternKernel(R.value); return { patterns: fillIn(K, n, SEEN, v), rbf: fillIn(wide, noise ** 2, SEEN, v) }; };
  const p = plot(box, alt, (W) => { const v = P.cruises[which.value - 1].v, f = downward(W, 330, [12, 27], [12, 15, 18, 21, 24, 27].map((t) => [t, num(t, 0)]), "temperature, °C"), w = ways(v), curve = (g, c, more) => line(path(g.map((t) => clamp(f.X(t), f.L, W)), Z.map(f.Y)), c, 2.2, more); return [330, f.s + curve(P.mean, "muted", 'stroke-dasharray="4 3"') + curve(w.rbf, "f1") + curve(w.patterns, "f4") + v.map((t, i) => (SEEN.includes(i) ? dot(f.X(t), f.Y(Z[i]), "ink", 5) : `<circle cx="${f.X(t).toFixed(1)}" cy="${f.Y(Z[i]).toFixed(1)}" r="3.6" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.3"/>`)).join("")]; });
  key(box, [["ink", "the two readings that we see", "dot"], ["muted", "hidden readings (open circles)", "dot"], ["f4", "from the patterns"], ["f1", "RBF over doublings"], ["muted", "the mean profile"]]); const out = quiet(box);
  const go = () => { p.redraw(); const v = P.cruises[which.value - 1].v, w = ways(v), all = (k) => rootMean(P.cruises.flatMap((c) => off(ways(c.v)[k], c.v))); say(out, "Error of this cruise: patterns ", [`${num(rootMean(off(w.patterns, v)), 2)} °C`], ", RBF ", [`${num(rootMean(off(w.rbf, v)), 2)} °C`], `. Of all ${P.cruises.length}: patterns `, [`${num(all("patterns"), 2)} °C`], ", RBF ", [`${num(all("rbf"), 2)} °C`], "."); }; for (const s of [which, R]) s.input.oninput = () => { s.put(); go(); }; go();
}

// ---- the same kernel from other features
function rotate(box, alt) {
  const tools = make("div", box, "tools"), A = slider(tools, "Turn by", 0, 90, 5, 30, (v) => `${v}°`), xs = range(0, 1, 0.01), ticks = [[0, "Jan"], [0.25, "Apr"], [0.5, "Jul"], [0.75, "Oct"]], [a, b] = halves(box, ["Two features", "Their kernel, around the first of July"]), pairOf = (x) => { const c = Math.cos(2 * Math.PI * x), s = 0.5 * Math.sin(4 * Math.PI * x) + 0.3, t = (A.value * Math.PI) / 180; return [Math.cos(t) * c - Math.sin(t) * s, Math.sin(t) * c + Math.cos(t) * s]; };
  const one = plot(a, alt, (W) => { const f = frame(W, 220, [0, 1], [-1.6, 1.6], { yticks: [-1, 0, 1], xticks: ticks, x: " ", y: " " }), v = xs.map(pairOf); return [220, f.s + [0, 1].map((i) => line(path(xs.map(f.X), v.map((q) => f.Y(q[i]))), ["f2", "f1"][i], 2.2)).join("")]; }), two = plot(b, "The kernel doesn't change", (W) => { const f = frame(W, 220, [0, 1], [-1.6, 1.6], { yticks: [-1, 0, 1], xticks: ticks, x: " ", y: "similarity" }), u = pairOf(0.5); return [220, f.s + plumb(f.X(0.5), f.Y(-1.6), f.T, "f1") + line(path(xs.map(f.X), xs.map((x) => f.Y(dotted(u, pairOf(x))))), "f4", 2.4)]; });
  key(box, [["f2", "first feature"], ["f1", "second feature"], ["f4", "the kernel"]]); A.input.oninput = () => { A.put(); one.redraw(); two.redraw(); };
}

const FIGURES = { weights, edge, project, modes, profile, rotate };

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
