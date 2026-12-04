# Contributing to GeoReSeT geotagged photos

Thanks for your interest. Bug reports, fixes and ideas are welcome.

## Reporting a problem

- **Code**: open an [issue](https://github.com/NoeFlandre/GeoReSeT-geotagged-photos/issues/new/choose) with the bug or feature form.
- **Data** (a wrong row, a missing file, a card error): open a discussion on the
  [dataset page](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/discussions).
- **Security**: do not open a public issue; follow [SECURITY.md](SECURITY.md).

## Setting up

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NoeFlandre/GeoReSeT-geotagged-photos.git
cd GeoReSeT-geotagged-photos
uv sync
make check
```

`make check` runs everything CI runs. It must pass before a pull request is merged.

## Making a change

1. Branch from `main` with a short-lived branch.
2. Write a failing test first, then the code that makes it pass.
3. Keep functions small: ruff, ty, 100% branch coverage and a CRAP score below 6 are enforced.
4. Document every public module, class and function with a docstring.
5. Run `make check`, then open a pull request against `main`. Fill in the template.

Pull requests are squash-merged, so the title becomes the commit message and the line in the release
notes. Write it in the imperative, as a sentence: "Retry the legend download on server errors".

Heavy jobs (GPU inference, large downloads, publishing to the Hub) run on Grid'5000, never in CI
and never on a laptop.

## Releases

Versions follow [Semantic Versioning](https://semver.org). A release is a `vX.Y.Z` tag on `main`; its
GitHub release lists the merged pull requests and names the dataset revision on the Hub that the code
produced.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
