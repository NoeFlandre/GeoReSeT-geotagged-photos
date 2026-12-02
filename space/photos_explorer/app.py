"""The Gradio app: one map, three ways to pick photos (a place, a text, a caption comparison), one gallery."""

from __future__ import annotations

from collections.abc import Callable

import gradio as gr

from photos_explorer import mapview, views
from photos_explorer.explore import Explorer, View

DATASET = "NoeFlandre/GeoReSeT-geotagged-photos"
ASSESSMENT = "NoeFlandre/GeoReSeT-Corpus-Assessment"
CODE = "https://github.com/NoeFlandre/GeoReSeT-geotagged-photos"
EXAMPLES = (
    "rice terraces on a hillside",
    "snow-covered mountain peaks",
    "a flooded street after heavy rain",
    "sand dunes in the desert",
    "vineyards on rolling hills",
    "mangroves along a muddy coast",
    "a dense tropical rainforest",
    "an open-pit mine",
)
MODELS = {"Gemma 4 E4B captions": "gemma", "LFM3-VL 2B captions": "lfm"}
TOUR = """
1. **Click the map.** The hexagons show where the photos are. Click anywhere to see the nearest photos.
2. **Search by text.** Describe a landscape: the photos whose captions say the most similar thing come
   up, pink on the map.
3. **Compare the captions.** Two models described every photo. Pick a photo where they agree, or where
   they don't, and read both side by side.
"""


def hero(photos: int, revision: str) -> str:
    """The page header: the title, the photo count and links to the dataset revision and its assessment."""
    dataset = views.link(f"https://huggingface.co/datasets/{DATASET}/tree/{revision}", "the dataset")
    assessment = views.link(f"https://huggingface.co/datasets/{ASSESSMENT}", "its assessment")
    return (
        "<div class='gp-hero'><h1>GeoReSeT photos explorer</h1>"
        f"<p>{photos:,} openly licensed geotagged photos from eight platforms, spread evenly over the Earth, "
        f"each described by two vision-language models. A sample of {dataset}; see also {assessment} and "
        f"{views.link(CODE, 'the code')}.</p></div>"
    )


FOOTER = f"""
Every photo keeps its own license, shown under it with a link to its source page, which names its author.
Photos marked "All Rights Reserved" are not shown. Street-level imagery © [Mapillary](https://www.mapillary.com)
contributors, CC BY-SA 4.0. Basemap © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors ©
[CARTO](https://carto.com/attributions). The captions are written by machines and nobody checked them.
Code: [GeoReSeT-geotagged-photos]({CODE}), MIT.
"""


def updates(view: View | None) -> tuple:
    """The new value of each output (shown, gallery, detail, map) for a view; no change for None."""
    if view is None:
        return (gr.skip(),) * 4
    return view.indices, view.gallery, view.detail, gr.HTML(points=view.points, focus=view.focus)


def _echo(text: str) -> str:
    return text


def build(explorer: Explorer, revision: str) -> gr.Blocks:
    """The Blocks of the Space. Launch them with the theme, CSS and script of `photos_explorer.theme`."""

    def click(value: str) -> tuple:
        return updates(explorer.at_click(value))

    def surprise() -> tuple:
        return updates(explorer.surprise())

    def search(text: str, label: str) -> tuple:
        return updates(explorer.search(text, MODELS[label]))

    def compare(kind: str) -> Callable[[], tuple]:
        return lambda: updates(explorer.compare(kind))

    def select(indices: list[int], event: gr.SelectData) -> str:
        return explorer.select(indices, event.index)

    with gr.Blocks(title="GeoReSeT photos explorer", fill_width=True) as demo:
        gr.HTML(hero(len(explorer.catalog), revision))
        with gr.Accordion("New here? A 30-second tour", open=False):
            gr.Markdown(TOUR)
        shown = gr.State([])
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                world = gr.HTML(**mapview.component_props(explorer.density()))
            with gr.Column(scale=2), gr.Tabs():
                with gr.Tab("Places"):
                    gr.Markdown("Click anywhere on the map to see the photos taken nearest to it.")
                    lucky = gr.Button("Surprise me", variant="primary")
                with gr.Tab("Search"):
                    query = gr.Textbox(label="Describe a landscape", placeholder=EXAMPLES[0])
                    model = gr.Radio(list(MODELS), value=next(iter(MODELS)), label="Search the captions of")
                    go = gr.Button("Search", variant="primary")
                    gr.Markdown("Or try one of these:")
                    with gr.Row():
                        chips = [gr.Button(e, size="sm", elem_classes="gp-chip") for e in EXAMPLES]
                with gr.Tab("Compare captions"):
                    gr.Markdown(
                        "Gemma 4 E4B and LFM3-VL 2B each described every photo. Their agreement is the "
                        "cosine similarity of the two captions' embeddings."
                    )
                    kinds = {
                        "different": gr.Button("Where they differ most", variant="primary"),
                        "similar": gr.Button("Where they agree most"),
                        "random": gr.Button("Any photo"),
                    }
        gallery = gr.Gallery(label="Photos", columns=8, height=240, allow_preview=False, object_fit="cover")
        detail = gr.HTML(views.EMPTY)
        gr.Markdown(FOOTER)

        outputs = [shown, gallery, detail, world]
        world.change(click, world, outputs)
        lucky.click(surprise, None, outputs)
        gr.on([go.click, query.submit], search, [query, model], outputs)
        for chip in chips:
            chip.click(_echo, chip, query).then(search, [query, model], outputs)
        for kind, button in kinds.items():
            button.click(compare(kind), None, outputs)
        gallery.select(select, shown, detail)
    return demo
