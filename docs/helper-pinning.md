# Shared helper pinning and updates

The numbered notebooks load [`notebooks/_shared/imagescv_nb.py`](../notebooks/_shared/imagescv_nb.py)
(and, for their offline tests, a fixture script or manifest) with a short
bootstrap cell:

```python
HELPER_REF = "<full 40-character commit SHA>"
HELPER_PATH = "notebooks/_shared/imagescv_nb.py"
HELPER_SHA256 = "<SHA-256 of that file>"
```

From a checkout, the notebook uses the local file. In Colab it downloads
`https://raw.githubusercontent.com/images-cv/images.cv/<HELPER_REF>/<path>`.
In both cases the bytes must match the pinned SHA-256.

`HELPER_REF` is a commit SHA, not a branch. A commit never changes, so a
notebook saved, shared or opened from an older revision keeps fetching the
exact helper it was tested with, even after the helper on `main` has
changed. The Colab badges still point at `main`: they open the current
notebook, which pins the current helper.

## Changing the helper (or a pinned fixture file)

1. Change `notebooks/_shared/imagescv_nb.py`. If you change one of the
   functions or constants the starter notebook or
   `examples/download_dataset.py` copies, update those copies too (CI
   compares them; the lists are `STARTER_COPIES` and `EXAMPLE_COPIES` in
   `tools/validate_repo.py`).
2. Update `HELPER_SHA256` (and any other changed `*_SHA256` pin) in every
   notebook that loads the file, and commit the helper together with the
   notebook code that needs it.
3. In a second commit, set `HELPER_REF` in every notebook to the full SHA
   of the commit from step 2 (`git rev-parse HEAD`).
4. Run `python tools/validate_repo.py` and `python -m pytest -q tests`.
   The validator fails unless `HELPER_REF` is a 40-character commit SHA,
   every notebook pins the same one, and every pinned file exists at that
   commit with the pinned SHA-256 (fixture manifests: every listed file
   too). It needs the full git history; the CI job checks out with
   `fetch-depth: 0`.
5. Merge with a merge commit (not squash or rebase), so the pinned commit
   stays in the history of `main`.

Never move `HELPER_REF` back to a branch name: a later helper change would
then break every older copy of the notebooks.
