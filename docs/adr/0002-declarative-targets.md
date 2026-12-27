---
status: accepted
date: 2026-10-27
---

# Targets are data: a target config with a closed set of variants, no per-target code

The claim of this repository is that one inference program serves every target and only the
conversion step differs. Intel, the second target, differs from CPU in its toolchain input (a
bundle, not the bare exported model), its runtime archive (many libraries, not one) and its
toolchain image tag. We decided that a target is described only by its target config and the files
in its directory. Shared code supports a closed set of named variants, for example
`toolchain.input` is `model` or `bundle`, and a target selects one. Shared code has no branch on
the target name and loads no code from a target directory. Thus the difference between two targets
is the difference between their two directories, which a reader can compare directly.

## Considered options

- **A Python module for each target**, with hooks that shared code calls (prepare the toolchain
  input, unpack the runtime). This is more flexible, but each target becomes a separate program
  again, and the claim of the repository is then no longer visible.
- **Config first, with a module as an escape route.** We rejected it because the escape route
  becomes the usual route at the first difficult target.

## Consequences

- A target that no variant covers adds a new variant to shared code. After that, every target can
  select it.
- If two targets differ by accident and not by need, we change shared code for all targets and do
  not add a config field. Examples: `fetch` extracts the full runtime archive for every target, and
  it tags each loaded toolchain image with the name in the target config, whatever tag the vendor
  gave the image.
- We add a variant only when a target needs it. The DEEPX needs that the current variants do not
  cover (a toolchain config that depends on the model, calibration images) wait for the DEEPX target.
  *Amended 2026-12-06:* the runtime path in the artifact store is no longer a DEEPX need. The next
  consequence covers it.
- *Added 2026-12-06:* each target config gives the paths of its runtime archive and its toolchain
  in the artifact store. `fetch` does not calculate these paths from the vendor and the version.
  The NVIDIA target showed the cause: its runtime directory (`NVIDIA_ORT`) is not its toolchain
  directory (`NVIDIA`), and one vendor publishes more than one runtime build. Thus the paths
  differ by need, and they are data in the target config.
- *Added 2026-12-27:* a toolchain config that depends on the model is a variant now. A file in a
  target's bundle directory whose name ends in `.template` is filled from the model manifest (input
  name, height, width) and goes into the bundle without that ending. Every other file goes in
  unchanged. The DEEPX target needs this, and every target can use it.
- *Added 2026-12-27:* calibration images are a variant now. A target config can name an archive of
  them by URL and sha256. `fetch` downloads the archive, checks it and extracts it next to the
  runtimes. The archive comes from the vendor's server, not from the OAAX artifact store, thus the
  target config gives its full URL. The DEEPX target needs this, and every target can use it.
  `convert` takes the images from the folder that `--calibration` names and puts the first
  `image_count` of them, by name, in the bundle. A template can take their number as
  `$image_count`.
