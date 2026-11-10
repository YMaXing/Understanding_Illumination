# heldout split

Put `<stem>.json` label files here (same schema as `../dev/`). Rules:

- Nothing in this split may be used to choose parameters. Tune on `dev`, then run `heldout` once per frozen
  configuration and report it as-is.
- No image here may also be in `dev`. `python -m edges.eval.run --split heldout` refuses a stem that's in `dev`, or
  a file byte-identical to a dev image. The dev images are also in `image_data/val_set/` as identical copies, so
  check before you label anything from there.
- Set `"image"` (relative to `--images`) whenever the stem appears in more than one place under `--images`.
