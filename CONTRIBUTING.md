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

Versions follow [Semantic Versioning](https://semver.org): a major version for a change that breaks the
command line or the dataset layout, a minor one for a new feature, a patch for a fix.

1. In a pull request, set the new version in `pyproject.toml`, in `__version__` in the package's `__init__.py`
   and in `CITATION.cff` (a test keeps the three equal), then run `uv lock`.
2. Once it is merged, tag `main` and push the tag:

   ```bash
   git tag -a vX.Y.Z -m vX.Y.Z && git push origin vX.Y.Z
   ```

3. The Release workflow checks the tag against `pyproject.toml`, builds the sdist and the wheel, and publishes
   a GitHub release with notes generated from the merged pull requests.
4. Edit the release notes: add a few lines of highlights, and name the dataset revision on the Hub that this
   code produced (for example `NoeFlandre/<dataset>@v2.5`).

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).
