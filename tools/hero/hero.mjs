// The hero image of the dataset card: the whole pipeline in hand-drawn icons (rough.js).
//
// Photo links from eight platforms become stored photos (deduplicated, capped per H3
// cell); SigLIP2 embeds and scores each photo, Gemma and LFM3-VL caption it, Harrier
// embeds the captions, and every table lands on the Hub, joined on the photo.
// `heroSvg()` returns a self-contained SVG (the font is embedded); run this file to
// render it to PNG, the format the Hugging Face card shows:
//
//   npm ci && npm run build
//
// The style is shared with the GeoReSeT-Corpus-Assessment card, so the two read as a set.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

import rough from "roughjs/bundled/rough.esm.js";

export const WIDTH = 1460;
export const HEIGHT = 420;
const PALETTE = 64;

// Field notebook: warm earth tones on paper, soft hatching, a handwritten hand.
const STYLE = {
  background: "#fbf6ec",
  ink: "#3b2f2a",
  muted: "#7a6a5c",
  paper: "#fffdf8",
  fills: {
    text: "#4f7cac",
    photo: "#d0663a",
    predict: "#8e5f9e",
    truth: "#6f9a55",
    score: "#e0a526",
  },
  hatching: {
    fillStyle: "hachure",
    hachureGap: 6,
    fillWeight: 1.6,
    hachureAngle: -41,
  },
  roughness: 1.5,
  strokeWidth: 2.2,
  font: "Patrick Hand",
};

// One shape or label of the drawing, kept as data so the labels can be listed.
// A shape's ``fill`` is a role of STYLE.fills (hatched), "paper", "ink" or none;
// ``solid`` fills a small shape flat, where hatching would be noise.
const box = (x, y, w, h, fill, options = {}) => ({
  kind: "box",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
const ellipse = (x, y, w, h, fill, options = {}) => ({
  kind: "ellipse",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
const polygon = (points, fill) => ({ kind: "polygon", points, fill });
const line = (points, strokeWidth = STYLE.strokeWidth) => ({
  kind: "line",
  points,
  strokeWidth,
});
const arrow = (points) => ({ kind: "arrow", points });
const dot = (x, y, size = 14) => ({ kind: "dot", x, y, size });
const text = (x, y, value, size, options = {}) => ({
  kind: "text",
  x,
  y,
  value,
  size,
  ...options,
});
const title = (x, y, value) => text(x, y, value, 28, { bold: true });
const caption = (x, y, value) => text(x, y, value, 19, { muted: true });

// --- Icons: (x, y) is the top-left corner of each ----------------------------

const globeIcon = (x, y) => [
  ellipse(x + 70, y + 70, 130, 130, "text"),
  ellipse(x + 70, y + 70, 60, 130),
  line([
    [x + 8, y + 70],
    [x + 132, y + 70],
  ]),
  polygon(
    [
      [x + 98, y + 34],
      [x + 126, y + 34],
      [x + 112, y + 72],
    ],
    "ink",
  ),
  ellipse(x + 112, y + 30, 34, 34, "paper"),
];

const photosIcon = (x, y) => [
  box(x + 30, y, 130, 100, "paper"),
  box(x + 15, y + 14, 130, 100, "paper"),
  box(x, y + 28, 130, 100, "photo"),
  box(x + 12, y + 40, 106, 76, "paper"),
  polygon(
    [
      [x + 16, y + 112],
      [x + 50, y + 70],
      [x + 72, y + 94],
      [x + 88, y + 80],
      [x + 114, y + 112],
    ],
    "photo",
  ),
  ellipse(x + 96, y + 58, 18, 18, "score", { solid: true }),
];

const eyeIcon = (x, y) => [
  polygon(
    [
      [x, y + 50],
      [x + 40, y + 16],
      [x + 110, y + 16],
      [x + 150, y + 50],
      [x + 110, y + 84],
      [x + 40, y + 84],
    ],
    "predict",
  ),
  ellipse(x + 75, y + 50, 56, 56, "paper"),
  dot(x + 75, y + 50, 22),
];

const bubbleIcon = (x, y) => [
  polygon(
    [
      [x + 40, y + 88],
      [x + 28, y + 122],
      [x + 72, y + 92],
    ],
    "predict",
  ),
  ellipse(x + 75, y + 55, 150, 100, "predict"),
  ...[-30, 0, 30].map((dx) => dot(x + 75 + dx, y + 55)),
];

const vectorIcon = (x, y) => [
  box(x + 20, y, 110, 100, "paper"),
  ...[30, 75, 50, 90, 20, 60].map((w, k) =>
    box(x + 30, y + 10 + k * 14, w, 10, "predict", { solid: true }),
  ),
];

const hubIcon = (x, y) => [
  box(x, y + 20, 150, 110, "score"),
  ellipse(x + 75, y + 130, 150, 40, "score"),
  ellipse(x + 75, y + 20, 150, 40, "paper"),
  line(
    [
      [x, y + 65],
      [x + 150, y + 65],
    ],
    1.6,
  ),
];

const SCENE = [
  // Where the photos come from, and the photos kept.
  ...globeIcon(60, 140),
  title(130, 320, "photo links"),
  caption(130, 348, "8 platforms"),
  arrow([
    [220, 210],
    [300, 210],
  ]),
  ...photosIcon(330, 145),
  title(410, 320, "stored photos"),
  caption(410, 348, "deduplicated · capped"),
  // Every stored photo goes to the image model and the two captioners; the captions are embedded.
  line([
    [500, 210],
    [550, 210],
  ]),
  dot(550, 210),
  arrow([
    [550, 210],
    [590, 90],
    [640, 70],
  ]),
  arrow([
    [550, 210],
    [640, 210],
  ]),
  arrow([
    [550, 210],
    [590, 330],
    [640, 350],
  ]),
  ...eyeIcon(660, 20),
  title(950, 66, "SigLIP2"),
  caption(950, 94, "embedding · landscape score"),
  ...bubbleIcon(660, 150),
  title(950, 206, "Gemma · LFM3-VL"),
  caption(950, 234, "two captions"),
  ...vectorIcon(650, 300),
  title(950, 346, "Harrier"),
  caption(950, 374, "caption embeddings"),
  // Everything lands in one dataset.
  arrow([
    [1110, 75],
    [1170, 120],
    [1205, 170],
  ]),
  arrow([
    [1140, 215],
    [1200, 215],
  ]),
  arrow([
    [1110, 355],
    [1170, 310],
    [1205, 260],
  ]),
  ...hubIcon(1230, 135),
  title(1305, 330, "on the Hub"),
  caption(1305, 358, "joined on the photo"),
];

/** Every label of the drawing, in drawing order. */
export const LABELS = SCENE.filter((item) => item.kind === "text").map(
  (item) => item.value,
);

/** Return the drawing as an SVG document; ``seed`` fixes the hand-drawn strokes. */
export function heroSvg(seed = 7) {
  const generator = rough.generator({
    options: {
      seed,
      stroke: STYLE.ink,
      roughness: STYLE.roughness,
      strokeWidth: STYLE.strokeWidth,
    },
  });
  const body = SCENE.map((item) => draw(generator, item)).join("\n");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${WIDTH} ${HEIGHT}" width="${WIDTH}" height="${HEIGHT}">
<style>${fontFace()}text{font-family:"${STYLE.font}",cursive;text-anchor:middle}</style>
<rect width="${WIDTH}" height="${HEIGHT}" fill="${STYLE.background}"/>
${body}
</svg>
`;
}

function fillOptions(fill, solid = false) {
  if (!fill) return {};
  const flat = { paper: STYLE.paper, ink: STYLE.ink }[fill];
  if (flat) return { fill: flat, fillStyle: "solid" };
  const colour = STYLE.fills[fill];
  return solid
    ? { fill: colour, fillStyle: "solid" }
    : { fill: colour, ...STYLE.hatching };
}

function draw(generator, item) {
  const options = fillOptions(item.fill, item.solid);
  switch (item.kind) {
    case "box":
      return paths(
        generator,
        generator.rectangle(item.x, item.y, item.w, item.h, options),
      );
    case "ellipse":
      return paths(
        generator,
        generator.ellipse(item.x, item.y, item.w, item.h, {
          ...options,
          ...(item.dashed ? { strokeLineDash: [8, 8] } : {}),
        }),
      );
    case "polygon":
      return paths(generator, generator.polygon(item.points, options));
    case "line":
      return paths(
        generator,
        generator.linearPath(item.points, { strokeWidth: item.strokeWidth }),
      );
    case "dot":
      return paths(
        generator,
        generator.circle(item.x, item.y, item.size, {
          ...fillOptions("ink"),
          roughness: 0.6,
        }),
      );
    case "arrow":
      return arrowPaths(generator, item.points);
    default:
      return label(item);
  }
}

// Coordinates to a tenth of a pixel: hatching can differ in the last float digit
// from run to run, and the file is smaller.
const rounded = (d) =>
  d.replace(/-?\d+\.\d+/g, (number) => Number(number).toFixed(1));

function paths(generator, drawable) {
  return generator
    .toPaths(drawable)
    .map(
      (path) =>
        `<path d="${rounded(path.d)}" stroke="${path.stroke}" stroke-width="${path.strokeWidth}" fill="${path.fill ?? "none"}"/>`,
    )
    .join("");
}

// A shaft through ``points`` (curved through three) and a two-stroke head.
function arrowPaths(generator, points) {
  const options = { strokeWidth: STYLE.strokeWidth - 0.5 };
  const [tipX, tipY] = points.at(-1);
  const [fromX, fromY] = points.at(-2);
  const angle = Math.atan2(tipY - fromY, tipX - fromX);
  const barb = (turn) => [
    tipX - 18 * Math.cos(angle + turn),
    tipY - 18 * Math.sin(angle + turn),
  ];
  return [
    points.length > 2
      ? generator.curve(points, options)
      : generator.linearPath(points, options),
    generator.linearPath([barb(0.45), [tipX, tipY], barb(-0.45)], options),
  ]
    .map((drawable) => paths(generator, drawable))
    .join("");
}

function label({ x, y, value, size, bold = false, muted = false }) {
  const weight = bold ? ' font-weight="700"' : "";
  const colour = muted ? STYLE.muted : STYLE.ink;
  const safe = value.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  return `<text x="${x}" y="${y}" font-size="${size}" fill="${colour}"${weight}>${safe}</text>`;
}

// Patrick Hand (SIL Open Font License), embedded so the SVG renders the same
// anywhere. Its "1" does not read as "l", which matters for F1.
function fontFace() {
  const file = createRequire(import.meta.url).resolve(
    "@fontsource/patrick-hand/files/patrick-hand-latin-400-normal.woff2",
  );
  const data = readFileSync(file).toString("base64");
  return `@font-face{font-family:"${STYLE.font}";src:url(data:font/woff2;base64,${data}) format("woff2")}`;
}

/** Render the drawing to ``output``: a PNG at twice the size, for sharp screens,
 * cut to 64 colours, which keeps the look at a fraction of the bytes. */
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
