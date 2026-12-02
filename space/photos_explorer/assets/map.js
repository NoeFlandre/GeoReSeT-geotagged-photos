// The map of the Space, run by Gradio when the component loads. `element`, `props`, `watch` come from
// gr.HTML; props.ramp, props.cells, props.points and props.focus from Python (photos_explorer/mapview.py).
const box = element.querySelector('.gp-map');
const map = new maplibregl.Map({
  container: box,
  style: 'https://basemaps.cartocdn.com/gl/dark-matter-nolabels-gl-style/style.json',
  center: [10, 25],
  zoom: 1.3,
  attributionControl: {compact: true},
});

// Density: the log of a cell's photo count picks its colour on the ramp.
const ramp = props.ramp;
const most = Math.log1p(Math.max(1, ...props.cells.map(c => c[1])));
const colour = n => ramp[Math.min(ramp.length - 1, Math.floor(Math.log1p(n) / most * ramp.length))];

const overlay = new deck.MapboxOverlay({interleaved: false, layers: []});
map.addControl(overlay);
const draw = () => overlay.setProps({layers: [
  new deck.H3HexagonLayer({
    id: 'density', data: props.cells, getHexagon: c => c[0], getFillColor: c => colour(c[1]),
    // Dimmed once zoomed in, so the points and the basemap show through.
    extruded: false, stroked: false, opacity: map.getZoom() > 4 ? 0.3 : 0.85,
    updateTriggers: {opacity: map.getZoom() > 4},
    parameters: {
      depthCompare: 'always', blend: true, blendColorOperation: 'add',
      blendColorSrcFactor: 'src-alpha', blendColorDstFactor: 'one',
    },
  }),
  new deck.ScatterplotLayer({
    id: 'photos', data: props.points, getPosition: p => [p[0], p[1]],
    getRadius: 6, radiusUnits: 'pixels', stroked: true, lineWidthMinPixels: 1,
    getFillColor: props.match, getLineColor: [11, 14, 20],
  }),
]});
map.on('load', draw);
map.on('zoomend', draw);

// A click sends its position to Python; Python answers with new points and, sometimes, a place to fly to.
map.on('click', e => {
  props.value = JSON.stringify({lat: e.lngLat.lat, lon: e.lngLat.lng, t: Date.now()});
});
watch(['points', 'focus'], () => {
  draw();
  if (props.focus) map.flyTo({center: props.focus, zoom: Math.max(map.getZoom(), 5), speed: 1.6});
});
