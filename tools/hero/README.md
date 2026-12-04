# Hero image

`hero.mjs` draws the pipeline shown at the top of the dataset card as hand-drawn icons, with
[rough.js](https://roughjs.com) and the Patrick Hand font (SIL OFL), embedded, in a "field notebook" style. It writes
`dataset/assets/pipeline.png`; `python -m georeset_photos card` uploads it with the card, at
`assets/pipeline.png`. Its style is shared with the hero image of
[GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment), so the two cards read as a set.

```bash
cd tools/hero
npm ci
npm test        # the drawing is deterministic and names every step
npm run build   # re-render the PNG (needs Playwright's Chromium)
```

The PNG is drawn at twice the canvas size for sharp screens and cut to 64 colours.
Change the drawing in `SCENE`; commit the new PNG with it.
