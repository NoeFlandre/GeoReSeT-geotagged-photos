// The hero image of the dataset card: the whole pipeline, hand-drawn with rough.js.
//
// Photo links from eight platforms become stored photos (deduplicated, density-capped
// per H3 cell, each with its license); models add an embedding, a landscape score,
// two captions and their embeddings; everything lands on the Hub, joined on the photo.
// The style is shared with the GeoReSeT-Corpus-Assessment card, so the two read as a set.
// `heroSvg()` returns a self-contained SVG (the font is embedded); run this file to
// render it to PNG, the format the Hugging Face card shows:
//
//   npm ci && npm run build
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

import rough from "roughjs/bundled/rough.esm.js";

export const WIDTH = 1600;
export const HEIGHT = 620;
const PALETTE = 64;

const INK = "#2b2b2b";
const STROKE = { strokeWidth: 2.5, roughness: 1.2 };
const MUTED = "#6b6b6b";
const FILLS = {
  text: "#7aa7e0",
  photo: "#f2a65a",
  predict: "#b18be0",
  truth: "#7cc48a",
  score: "#f0cf4f",
};

// One shape or label of the drawing. Kept as data so the labels can be listed.
const box = (x, y, w, h, fill) => ({ kind: "box", x, y, w, h, fill });
const card = (x, y, w, h) => ({ kind: "card", x, y, w, h });
const pill = (x, y, w, fill) => ({ kind: "pill", x, y, w, fill });
const arrow = (points) => ({ kind: "arrow", points });
const line = (points) => ({ kind: "line", points });
const dot = (x, y) => ({ kind: "dot", x, y });
const text = (x, y, value, size = 26, options = {}) => ({
  kind: "text",
  x,
  y,
  value,
  size,
  ...options,
});

const SCENE = [
  // Where the photos come from: public links with coordinates, on eight platforms.
  box(40, 130, 360, 360, FILLS.text),
  text(220, 178, "photo links", 34, { bold: true }),
  text(220, 214, "8 platforms · with coordinates", 21, { color: MUTED }),
  pill(68, 240, 145, FILLS.text),
  text(140, 271, "Flickr"),
  pill(227, 240, 145, FILLS.text),
  text(300, 271, "Mapillary"),
  pill(68, 300, 145, FILLS.text),
  text(140, 331, "Wikimedia"),
  pill(227, 300, 145, FILLS.text),
  text(300, 331, "iNaturalist"),
  pill(68, 360, 304, FILLS.text),
  text(220, 391, "4 camera-trap sets"),
  text(220, 452, "iNaturalist: landscape subset", 20, { color: MUTED }),

  arrow([
    [410, 310],
    [440, 298],
    [470, 310],
  ]),

  // The photos themselves, cleaned.
  box(480, 130, 320, 360, FILLS.photo),
  text(640, 178, "stored photos", 34, { bold: true }),
  text(640, 214, "each keeps its license", 21, { color: MUTED }),
  card(505, 236, 270, 70),
  text(640, 268, "download", 28, { bold: true }),
  text(640, 293, "Parquet shards", 20, { color: MUTED }),
  card(505, 320, 270, 70),
  text(640, 352, "deduplicate", 28, { bold: true }),
  text(640, 377, "one row per photo", 20, { color: MUTED }),
  card(505, 404, 270, 70),
  text(640, 436, "density cap", 28, { bold: true }),
  text(640, 461, "per H3 cell", 20, { color: MUTED }),

  arrow([
    [810, 310],
    [840, 298],
    [870, 310],
  ]),

  // What the models add to each photo.
  box(880, 60, 330, 500, FILLS.predict),
  text(1045, 108, "models", 34, { bold: true }),
  text(1045, 142, "on Grid'5000 GPUs", 21, { color: MUTED }),
  card(905, 164, 280, 76),
  text(1045, 200, "SigLIP2", 30, { bold: true }),
  text(1045, 228, "embedding · landscape score", 20, { color: MUTED }),
  card(905, 254, 280, 76),
  text(1045, 290, "Gemma 4 E4B", 30, { bold: true }),
  text(1045, 318, "caption, prompt caption-v2", 20, { color: MUTED }),
  card(905, 344, 280, 76),
  text(1045, 380, "LFM3-VL-2B", 30, { bold: true }),
  text(1045, 408, "second caption, same prompt", 20, { color: MUTED }),
  card(905, 434, 280, 76),
  text(1045, 470, "Harrier", 30, { bold: true }),
  text(1045, 498, "caption embedding", 20, { color: MUTED }),

  arrow([
    [1220, 310],
    [1250, 298],
    [1280, 310],
  ]),

  // The dataset: one config per table, all joined on the photo.
  box(1290, 60, 270, 500, FILLS.score),
  text(1425, 108, "on the Hub", 34, { bold: true }),
  text(1425, 142, "joined on the photo", 21, { color: MUTED }),
  pill(1318, 170, 214, FILLS.score),
  text(1425, 201, "photos"),
  pill(1318, 232, 214, FILLS.score),
  text(1425, 263, "captions"),
  pill(1318, 294, 214, FILLS.score),
  text(1425, 325, "embeddings"),
  pill(1318, 356, 214, FILLS.score),
  text(1425, 387, "landscape scores"),
  pill(1318, 418, 214, FILLS.score),
  text(1425, 449, "maps per H3 cell"),
  text(1425, 520, "+ explorer Space", 21, { color: MUTED }),
];

/** Every label of the drawing, in drawing order. */
export const LABELS = SCENE.filter((item) => item.kind === "text").map(
  (item) => item.value,
);

/** Return the drawing as an SVG document; ``seed`` fixes the hand-drawn strokes. */
export function heroSvg(seed = 7) {
  const generator = rough.generator({ options: { seed, stroke: INK } });
  const body = SCENE.map((item) => draw(generator, item)).join("\n");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${HEIGHT}" width="${WIDTH}" height="${HEIGHT}">
<style>${fontFace()}text{font-family:"Patrick Hand",cursive;text-anchor:middle;fill:${INK}}</style>
<rect width="${WIDTH}" height="${HEIGHT}" fill="#ffffff"/>
${body}
</svg>
`;
}

function draw(generator, item) {
  switch (item.kind) {
    case "box":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, item.h, {
          fill: item.fill,
          fillStyle: "hachure",
          hachureGap: 11,
          fillWeight: 1.2,
          strokeWidth: 2,
          roughness: 1.4,
        }),
      );
    case "card":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, item.h, {
          fill: "#ffffff",
          fillStyle: "solid",
          strokeWidth: 2,
          roughness: 1.4,
        }),
      );
    case "pill":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, 44, {
          fill: "#ffffff",
          fillStyle: "solid",
          stroke: item.fill,
          strokeWidth: 2.5,
          roughness: 1.1,
        }),
      );
    case "arrow":
      return arrowPaths(generator, item.points);
    case "dot":
      return paths(
        generator,
        generator.circle(item.x, item.y, 14, {
          fill: INK,
          fillStyle: "solid",
          roughness: 0.8,
        }),
      );
    case "line":
      return paths(generator, generator.linearPath(item.points, STROKE));
    default:
      return label(item);
  }
}

function paths(generator, drawable) {
  return generator
    .toPaths(drawable)
    .map(
      (path) =>
        `<path d="${path.d}" stroke="${path.stroke}" stroke-width="${path.strokeWidth}" fill="${path.fill ?? "none"}"/>`,
    )
    .join("");
}

// A curved shaft through ``points`` and a two-stroke head on the last one.
function arrowPaths(generator, points) {
  const options = STROKE;
  const [tipX, tipY] = points.at(-1);
  const [fromX, fromY] = points.at(-2);
  const angle = Math.atan2(tipY - fromY, tipX - fromX);
  const barb = (turn) => [
    tipX - 18 * Math.cos(angle + turn),
    tipY - 18 * Math.sin(angle + turn),
  ];
  return [
    generator.curve(points, options),
    generator.linearPath([barb(0.45), [tipX, tipY], barb(-0.45)], options),
  ]
    .map((drawable) => paths(generator, drawable))
    .join("");
}

function label({ x, y, value, size, bold = false, color = INK }) {
  const weight = bold ? ' font-weight="700"' : "";
  const safe = value.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  return `<text x="${x}" y="${y}" font-size="${size}" fill="${color}"${weight}>${safe}</text>`;
}

// Patrick Hand (SIL Open Font License), embedded so the SVG renders the same
// anywhere. Its "1" does not read as "l", which matters for F1.
function fontFace() {
  const file = createRequire(import.meta.url).resolve(
    "@fontsource/patrick-hand/files/patrick-hand-latin-400-normal.woff2",
  );
  const data = readFileSync(file).toString("base64");
  return `@font-face{font-family:"Patrick Hand";src:url(data:font/woff2;base64,${data}) format("woff2")}`;
}

/** Render the drawing to ``output``: a PNG at twice the size, for sharp screens,
 * cut to 64 colours, which keeps the look at a quarter of the bytes. */
async function render(output) {
  const { chromium } = await import("playwright");
  const { default: UPNG } = await import("upng-js");
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: WIDTH, height: HEIGHT },
    deviceScaleFactor: 2,
  });
  await page.setContent(`<body style="margin:0">${heroSvg()}</body>`);
  await page.evaluate(() => document.fonts.ready);
  const image = UPNG.decode(await page.locator("svg").screenshot());
  await browser.close();
  const rgba = UPNG.toRGBA8(image);
  writeFileSync(
    output,
    Buffer.from(UPNG.encode(rgba, image.width, image.height, PALETTE)),
  );
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  await render(process.argv[2] ?? "pipeline.png");
}
