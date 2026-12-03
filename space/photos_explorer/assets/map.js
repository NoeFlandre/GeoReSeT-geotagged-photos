// Adapted from the GeoReSeT Corpus Explorer's assets/map.js (GeoReSeT-Corpus main, 4851216): the same map,
// layers, search, comparison and similar places, for photos. The shared package is the planned next step.
// The world map: a MapLibre dark basemap with deck.gl H3 hexagons on top. Runs as the `js_on_load` of a
// gr.HTML component (`element`, `props`, `trigger` and `watch` come from Gradio). `props.names` gives the
// languages with a colour of their own. `props.value` (JSON) carries the cells of the layers the filters keep,
// one row per cell: [cell, sentences, PCA colour or null, most frequent language, main source]; the PCA
// label; and the search, selection and comparison.
//
// The layer buttons colour the cells by sentence density (log scale, additive blending: dense places glow),
// by PCA, by language or by source. On top, from `props.value` (JSON): a search's matches, the places that
// read like the selected one, or a comparison of two queries, each with a dot per cell so they show at world
// zoom; and the selected cell. Clicking a cell triggers `pick`; "Places like this" triggers `similar`.
const { MapboxOverlay, H3HexagonLayer, ScatterplotLayer } = deck;
const RAMP = [[42, 10, 74], [106, 27, 154], [194, 24, 91], [255, 90, 54], [255, 176, 0], [255, 243, 176]];
const MATCH = [255, 61, 139];
const ALIKE = [34, 211, 238];
const FIRST = [45, 212, 191];
const SECOND = [255, 61, 139];
const SOURCES = {
  flickr: ["Flickr", [255, 176, 0]],
  mapillary: ["Mapillary", [126, 231, 135]],
  inaturalist: ["iNaturalist", [121, 192, 255]],
  wikimedia: ["Wikimedia", [210, 168, 255]],
  snapshotusa: ["Snapshot USA", [255, 217, 61]],
  wildobs: ["WildObs", [46, 196, 182]],
  iwildcam: ["iWildCam", [241, 91, 181]],
  wildlife_insights: ["Wildlife Insights", [160, 196, 255]],
};
const PALETTE = [
  [255, 107, 107], [255, 217, 61], [107, 203, 119], [77, 150, 255], [199, 125, 255],
  [255, 159, 28], [46, 196, 182], [241, 91, 181], [160, 196, 255], [230, 230, 230],
];
const OTHER = [90, 98, 114];
const GLOW = { blend: true, blendColorOperation: "add", blendColorSrcFactor: "src-alpha", blendColorDstFactor: "one" };

const map = new maplibregl.Map({
  container: element.querySelector(".gx-map"),
  style: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
  center: [10, 28], zoom: 1.4, minZoom: 1, maxZoom: 9,
  attributionControl: { compact: true }, renderWorldCopies: false,
});
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
const overlay = new MapboxOverlay({ interleaved: true, layers: [] });
map.addControl(overlay);

const names = props.names || {};
const languages = Object.keys(names);
let layer = "density";
let labels;
let top = 1;
let cells = [];

const share = (n) => Math.min(1, Math.log1p(n) / Math.log1p(top));
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const center = (cell) => h3.cellToLatLng(cell).reverse();

function ramp(n) {
  const x = share(n) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  return RAMP[i].map((a, j) => Math.round(a + (RAMP[i + 1][j] - a) * (x - i)));
}

function colour(d) {
  const alpha = Math.round(110 + 145 * share(d[1]));
  if (layer === "pca") return d[2] ? [...rgb(d[2]), 235] : [0, 0, 0, 0];
  if (layer === "language") return [...(PALETTE[languages.indexOf(d[3])] || OTHER), alpha];
  if (layer === "source") return [...SOURCES[d[4]][1], alpha];
  return [...ramp(d[1]), alpha];
}

function state() {
  try { return JSON.parse(props.value || "{}"); } catch { return {}; }
}

// The cells of the layers the filters keep, and the colour scale's top (the 99th percentile of their counts).
function refreshLayers() {
  cells = state().cells || [];
  const sorted = cells.map((d) => d[1]).sort((a, b) => a - b);
  top = sorted[Math.floor(sorted.length * 0.99)] || 1;
}

function tooltip({ object, layer: shown }) {
  if (!object || !shown) return null;
  const n = (v, unit) => `${v.toLocaleString()} ${unit}${v === 1 ? "" : "s"}`;
  if (shown.id === "cells") {
    const extra = layer === "language" ? ` · ${object[3]}`
      : layer === "source" ? ` · mostly ${SOURCES[object[4]][0]}` : "";
    return { text: n(object[1], "photo") + extra, className: "gx-tooltip" };
  }
  if (shown.id.startsWith("matches")) return { text: n(object[1], "match"), className: "gx-tooltip" };
  return null;
}

// One overlay: hexagons, and a glowing dot on each so they show at world zoom.
function overlayLayers(id, data, fill, radius) {
  return [
    new H3HexagonLayer({
      id, data, beforeId: labels, getHexagon: (d) => d[0], getFillColor: fill, stroked: true,
      getLineColor: [255, 255, 255, 120], lineWidthMinPixels: 1, extruded: false, pickable: true, parameters: GLOW,
    }),
    new ScatterplotLayer({
      id: `${id}-dots`, data, getPosition: (d) => center(d[0]), getRadius: radius, radiusUnits: "pixels",
      getFillColor: fill, stroked: true, getLineColor: [255, 255, 255, 200], lineWidthMinPixels: 1,
      pickable: true, parameters: GLOW,
    }),
  ];
}

// PCA is offered when the filters have one of their own; otherwise its button is off and the map shows density.
function offerPca() {
  const off = state().pca_scope === null;
  const button = element.querySelector('.gx-layers button[data-layer="pca"]');
  button.disabled = off;
  button.title = off ? "PCA needs all sentences, a set of sources, or one language" : "";
  if (off && layer === "pca") switchLayer("density");
}

function switchLayer(name) {
  layer = name;
  element.querySelectorAll(".gx-layers button").forEach((b) => b.classList.toggle("on", b.dataset.layer === name));
}

function render() {
  refreshLayers();
  offerPca();
  const { matches = [], similar = [], compare = [], selected } = state();
  const busy = matches.length + similar.length + compare.length > 0;
  const most = matches.reduce((m, d) => Math.max(m, d[1]), 1);
  const widest = compare.reduce((m, d) => Math.max(m, Math.abs(d[1])), 1e-6);
  const lean = (d) => [...(d[1] >= 0 ? FIRST : SECOND), Math.round(80 + 175 * Math.abs(d[1]) / widest)];
  overlay.setProps({
    getTooltip: tooltip,
    onClick: ({ object }) => object && trigger("pick", { cell: object[0] }),
    layers: [
      new H3HexagonLayer({
        id: "cells", data: cells, beforeId: labels, getHexagon: (d) => d[0], getFillColor: colour,
        stroked: false, extruded: false, pickable: true, opacity: busy ? 0.25 : 0.9,
        parameters: layer === "density" ? GLOW : {}, updateTriggers: { getFillColor: layer },
      }),
      ...overlayLayers("matches", matches, (d) => [...MATCH, Math.round(110 + 145 * Math.sqrt(d[1] / most))],
        (d) => 3 + 7 * Math.sqrt(d[1] / most)),
      ...overlayLayers("similar", similar, (d) => [...ALIKE, Math.round(60 + 195 * Math.max(0, d[1]))], 5),
      ...overlayLayers("compare", compare, lean, (d) => 3 + 6 * Math.abs(d[1]) / widest),
      new H3HexagonLayer({
        id: "selected", data: selected ? [[selected]] : [], getHexagon: (d) => d[0], filled: false, stroked: true,
        extruded: false, getLineColor: [255, 255, 255, 255], lineWidthMinPixels: 2.5,
      }),
    ],
  });
  element.querySelector(".gx-alike").hidden = !selected || compare.length > 0;
  legend(matches.length > 0, similar.length > 0, compare.length > 0, state().pca_label);
}

function swatch(colour, text, round) {
  return `<span class="gx-swatch${round ? " gx-round" : ""}" style="background: rgb(${colour.join(",")})"></span>` +
    `<span>${text}</span>`;
}

function legend(matches, similar, compare, pcaLabel) {
  const parts = {
    density: '<span class="gx-ramp"></span><span>fewer → more photos</span>',
    pca: `<span>PCA of each place's mean caption vector, for ${pcaLabel}: similar colours, similar photos</span>`,
    language: languages.map((code, i) => swatch(PALETTE[i], names[code] || code)).join("") + swatch(OTHER, "other"),
    source: Object.values(SOURCES).map(([text, colour]) => swatch(colour, text)).join(""),
  };
  let html = parts[layer];
  if (matches) html += swatch(MATCH, "search matches", true);
  if (similar) html += swatch(ALIKE, "places alike", true);
  if (compare) html += swatch(FIRST, "first query", true) + swatch(SECOND, "second query", true);
  element.querySelector(".gx-legend").innerHTML = html;
}

function focus() {
  const { focus: cell } = state();
  if (cell) map.flyTo({ center: center(cell), zoom: Math.max(map.getZoom(), 5), speed: 1.4 });
}

element.querySelectorAll(".gx-layers button").forEach((button) => {
  button.addEventListener("click", () => {
    if (button.disabled) return;
    switchLayer(button.dataset.layer);
    render();
  });
});
element.querySelector(".gx-alike").addEventListener("click", () => trigger("similar", { cell: state().selected }));

map.on("load", () => {
  labels = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
  render();
  focus();
});
watch("value", () => { render(); focus(); });
