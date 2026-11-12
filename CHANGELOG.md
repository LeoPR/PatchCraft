# Changelog

All notable changes to PatchCraft will be documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- **pyo3 moves from 0.22.6 to 0.29.3, and the minimum Rust from 1.82 to
  1.83.** 0.22.6 carries three advisories, each fixed by 0.29:
  GHSA-36hh-v3qg-5jq4 (an out-of-bounds read in the `nth` methods of the
  list and tuple iterators), GHSA-chgr-c6px-7xpp (a missing `Sync` bound on
  `PyCFunction::new_closure`) and GHSA-pph8-gcv7-4qj5 (an unterminated read
  in `PyString::from_object`). The kernel uses none of those functions: its
  one entry point takes integers and a short string. But a wheel that bundles
  a flagged version shows up in every scanner, and 0.29 is the first version
  without them. It needs Rust 1.83, released in November 2024, so the floor
  job builds with 1.83; pyo3 0.30 needs 1.85 and brings nothing more here.
  The one code change is the rename of `allow_threads` to `detach`, which
  releases the GIL in the same way. After the move, OSV reports no advisory
  for any of the 21 crates in `Cargo.lock`.

### Added

- **A DOI.** Zenodo archives every release from 0.6.1 on, and
  `CITATION.cff`, the three READMEs and the BibTeX entry in GUIDE §9 now
  carry the concept DOI, 10.5281/zenodo.23461081, which resolves to the
  latest version. The 0.6.1 record is 10.5281/zenodo.23461082.

### Changed

- **The suite runs on Ubuntu 26.10.** GitHub has no runner for that release,
  so a job runs in the `ubuntu:26.10` container, builds the accelerator with
  the release's own python3 (3.14) and Rust (1.97) and runs the whole suite
  on both paths with the versions `uv.lock` pins. Checked by hand before the
  job existed: in that container, the published 0.6.1 wheel and the sdist
  built with the distribution's Rust pass the suite on both paths.

## [0.6.1] - 2026-10-18

A fix release. `stitch` with hann or gaussian builds its denominator without
the cancellation that, from 0.5.0, missed by thousands of eps on the last
`patch - stride` rows and columns and reached zero at large patches; the
accelerator takes only a plain CPU tensor, where it lost forward-mode
tangents, crashed on null pointers and recorded wrong programs under tracers;
and an install without the accelerator compiles a first call as one graph.
On the CPU no returned value changes outside the cancelled band. The
accelerated suite now also runs on macOS arm64 and Linux aarch64. The full
suite passes on both code paths at the declared floor and at the newest
releases, and the 126,736-geometry sweep passes on both paths.

### Added

- **Nine images in the GUIDE**, each drawn by `tools/make_guide_figures.py`
  from computed tensors, the library's own output wherever an image shows
  what a call returns: the two silent defects of a hand-rolled
  `unfold` and `fold`, the patch order, the count map and what `reconstruct`
  does where patches disagree, a per-patch threshold averaged into grey, the
  pixels a float round trip misses at counts of 3, 6 and 9, the three windows
  of `stitch`, a blur with and without a halo, the stride applied twice to
  `PatchMeta`, and `resize(..., antialias=True)` on a zone plate. The
  paragraph under each image states numbers, and the script asserts every one
  before it draws. `tests/test_docs_figures.py` runs its `--check`, which
  renders again and fails if a committed image differs from the fresh render
  on more than 0.1 percent of its pixels outside the labels, if a caption no
  longer states a measured number, or if an image and the GUIDE stop linking
  to each other. Falsified: a 400-pixel change and a 1/255 shift across one
  panel fail it, and one pixel off by 1/255 does not. The test image is the
  outreach one computed in float64 and put on the 8-bit grid, so that a
  last-bit difference between CPUs, which a vectorized float32 `cos` may
  produce, reaches no pixel. The pair figure halves that image with the PIL
  backend, in integers: halved in float by torch, 2166 of its 12288 values
  sit within 1e-4 of a rounding tie, and the Linux and Windows builds broke
  enough of those ties differently to fail the check on every Linux cell. It
  passes on both code paths, at torch 2.6 with Pillow 10.1 and at torch 2.14
  with Pillow 12.3.
  The images add 263 KB to the sdist, which carries them because the suite
  it ships runs the check.
- **A dry run of the release workflow.** `release.yml` without a tag runs
  the same tests, builds the sdist and all six wheels, and applies every
  gate, then stops: `publish-pypi` and `github-release` now run only on a
  tag. It starts by hand, with a choice of `ubuntu-26.04` for the Linux
  x86_64 jobs, and by itself on a push to `main` or a pull request that
  changes a packaging file, so a Dependabot pull request for cibuildwheel or
  the artifact actions is built before it is merged. Without a tag the
  artifacts carry setuptools-scm's development version, and
  `tools/check_dist.py --allow-local` accepts its local segment while every
  other check still applies; a release never passes the flag.

### Changed

- GUIDE §1 gave the reason `stitch` under the uniform window agrees with
  `reconstruct` as an exact multiply by ones, and the sign of a zero as the
  only bit that differs. Since 0.6.0 an overlapping grid goes to
  `reconstruct` itself, and on a non-overlapping one a NaN may also change
  its bits; the paragraph now says both. CONTRIBUTING's layout lists the
  tests and tools it was missing, and no longer says `extract` uses
  `F.unfold`.
- **CI ahead of the Ubuntu 26.04 move.** GitHub moves `ubuntu-latest` from
  Ubuntu 24.04 to 26.04 between 2026-10-19 and 2026-11-19, and a job on that
  label can land on either image while it moves. `release.yml` now runs its
  Linux x86_64 jobs on `ubuntu-24.04` by name, so a release is never the
  first run on the new image, the manylinux build in Docker least of all.
  `test.yml` also runs a pure cell on Python 3.14, the accelerated job and
  the floor job on `ubuntu-26.04` by name, so the suite, figures included, is
  seen there before the label moves. Both are temporary: the 26.04 entries go
  once the move is over, and moving the release is a change of its own.
  CONTRIBUTING's description of CI now names the floor job, which it had
  left out, and says that CI runs on pushes to `main` and on pull requests
  against it rather than on every push. Its ruff command and GUIDE §9's now
  check `tools`, as CI does.
- **`astral-sh/setup-uv` moves from `@v7` to `@v10.2.0`, an exact tag.**
  Since v8 setup-uv publishes no major tags, so `@v7` was frozen at v7.6.0,
  and its releases are immutable. The gain is the check v10.1.0 added: the
  uv binary is verified against a known sha256, which v7.6.0 skips for every
  uv newer than 0.10.10, so for months CI installed uv unchecked, including
  the copy that runs `uv build` for the files on PyPI. `version:
  latest-known` installs the newest uv in the action's own checksum table,
  0.12.17 at v10.2.0, so uv moves only when the pin does; until now CI took
  each uv on the day it came out, and 0.5.6, 0.5.7 and 0.6.0 were built with
  a uv two to three days old. `prune-cache: true` keeps the cache as v7 saved
  it, because v9 stopped pruning by default and an unpruned Linux key would
  hold about 3 GB of torch and CUDA wheels against GitHub's 10 GB per
  repository. From v10, `build-pure` no longer caches on a tag push. v10.3.0
  is two days old and is skipped. The other actions keep their pins: no
  release since them fixes anything this repository uses.
- **Every GitHub Action is pinned to an exact version, and Dependabot
  proposes the updates.** `actions/checkout@v5.1.0`,
  `actions/upload-artifact@v6.0.0`, `actions/download-artifact@v7.0.0` and
  `softprops/action-gh-release@v3.0.3` are the commits the floating majors
  resolved to, so nothing CI runs changed. `pypa/gh-action-pypi-publish` is
  pinned to the commit of `release/v1` rather than to the tag `v1.14.2`: the
  action runs the upload in the image tagged with its ref, and the commit's
  image is the build that has published every release through Trusted
  Publishing, while the tag names a separate build of the same commit. The
  cost is that Dependabot raises no alerts for an action pinned to a commit.
  `dtolnay/rust-toolchain` stays on its branch refs, its documented usage.
  `.github/dependabot.yml` checks on the first of each month, skips any
  release younger than 14 days, and keeps the actions CI exercises apart from
  those only a release runs. A new major arrives on its own, and the three
  declined today (checkout 6 and 7, upload-artifact 7, download-artifact 8)
  are recorded as ignored.
- **CONTRIBUTING says what to do when a release run fails**, and no longer
  says that a failed pipeline never costs a number. Since July 2026 PyPI
  refuses new files for a release more than 14 days after its first upload,
  with HTTP 400 "Uploading new files to releases older than 14 days is not
  allowed.", which `skip-existing` does not skip. The steps, read from
  PyPI's upload code, twine 7.0.0 and GitHub's documentation, depend on
  whether any file reached PyPI: move the tag to a fix only while none has,
  re-run the failed jobs within the 14 days once some have, and re-run or
  recreate only the GitHub Release once PyPI has all seven. An identical
  file is still a no-op at any age, because PyPI checks for duplicates
  before the date.
- **The accelerated suite runs on macOS arm64 and Linux aarch64.**
  `release.yml` builds those two wheels on `macos-latest` and
  `ubuntu-24.04-arm`, but their kernel had never run in CI: the accelerated
  job ran on x86_64 Ubuntu and Windows only. Both runners now join it, and the
  whole suite passes through the kernel on both, every geometry checked with
  `torch.equal` against the pure path. The macOS x86_64 wheel is still
  untested, because torch has published no macOS x86_64 wheel since 2.3.0,
  below the declared floor.

### Fixed

- **`stitch` builds its hann and gaussian denominator without cancelling.**
  From 0.3.0 (first released in 0.5.0) each 1-D window sum was the
  difference of two cumulative sums of its stride residue, and on the last
  `patch - stride` rows and columns, where every covering patch sees the
  pixel near its far edge, the two partial sums were large and their
  difference a few small edge weights. Measured on 0.6.0 with all-ones
  patches, the same at torch 2.6 and 2.14, in float32 hann: 2.4e-03 above 1
  at 288x288, patch 256, stride 32 (2.0e+04 eps); a single 256 patch missed
  by 6,696 eps at stride 128 and by 4.1e-02 at stride 1; and the sum reached
  exactly zero first at patch 616 and stride 1, so the floor divided covered
  pixels by the smallest normal and a 1x616 strip came back near 2e33 (inf
  in float16). At those geometries gaussian missed by up to 1,359 eps, at
  patch 256 and stride 1, and float64 hann by up to 3.6e+05 eps there and
  4.3e+06 on the strip. Each sum now has nothing subtracted: prefix and
  suffix sums of the window's stride-long blocks and, where an axis has
  fewer patches than blocks, a suffix sum of one chunk of them plus a prefix
  sum of the next. On the CPU and CUDA they accumulate in float64, so a
  float32 sum is rounded once, to the correctly rounded value, which 0 of
  1,262,902 sums missed at patches from 256 to 4096, and a float64 sum is
  rounded at each addition. A pixel covered K times then comes back within
  `(K + 1)·eps·|v|`, the bound `reconstruct` carries, and in half
  precision bit for bit, measured at coverages up to 1,089; every case above
  is now within 3 eps, and THEORY §9.2 and §9.9 state both bounds and where
  the second holds. On the CPU only that band changes: against a frozen copy
  of the old function, 2,747,856 of 2,747,856 window sums outside it are
  bit-identical, over 3,600 window geometries in float32 and float64, and
  the accelerated and pure paths stay bit-identical. On CUDA, measured once
  outside CI on an RTX 3060 with torch 2.14.0+cu130, the float32 sums now
  match the CPU's bit for bit, where 0.6.0's differed from them, so float32
  values outside the band move there as well, by at most `4.4·eps·|v|` at
  3x127x127, patch 64, stride 1; float64 values do not move. The sums stay
  on the patches' device, as they did, and on a device other than the CPU,
  CUDA and meta, such as MPS, which lacks float64 and was not measured, they
  accumulate in the window's own dtype. They cost about what they did. Per
  axis, over 172 geometries with one thread, in three runs at torch 2.14 and
  one at 2.6, they take a median of 0.54 to 0.59 of the old time, and never
  more than 0.8, where the axis has at least as many patches as blocks, and
  a median of 1.07 to 1.16 times, slower in most of them, where it has fewer.
  With the same kernel binary, a whole `stitch` call takes as long
  as on 0.6.0 or less where every axis has at least as many patches as
  blocks, as at 3x512x512 with patch 64 and stride 32, 3x127x127 with patch
  64 and stride 1, and a 1x2047 strip at patch 1024 and stride 1, and up to
  8 percent longer, about 0.1 ms, where an axis has fewer, as at 3x264x264
  with patch 256 and stride 8. The new tests in `tests/test_stitch.py`
  (`test_round_trip_within_the_count_bound`, `test_stitch_of_ones_is_one`,
  `test_window_fold_is_a_direct_sum`), with
  `test_hann_corner_band_survives_large_patches`, which held the computed
  denominator only to 1e-9 and now holds the count bound, fail 212 of 295
  cases on 0.6.0 at torch 2.6 and 216 at torch 2.14. Two earlier entries said
  otherwise and are corrected here: 0.3.0's "hann/gaussian may differ by
  ULPs (summation order)" and 0.5.1's attribution of the 1.17e-05 in GUIDE
  §1 to summation order. That number was this defect; GUIDE §1 now prints
  2.384185791015625e-07, which is summation order, and the three READMEs
  quote it.
- **The accelerator takes only a plain tensor.** Up to 0.6.0 it handed a
  call back to torch only when the patches required grad and, from 0.5.6,
  when their `data_ptr()` raised. Measured on 0.6.0 at torch 2.6 and 2.14,
  that let through:
  - a `torch.autograd.forward_ad` dual, which came back without its tangent
    in 88 of 96 calls (six geometries, four operations, four dtypes) with
    the accelerator and in none without it, so `torch.func.linearize` and
    the forward-mode `jacobian` returned zeros (`torch.func.jvp` and reverse
    mode were never affected);
  - tensors whose `data_ptr()` is null rather than raising, from
    `torch.func.functionalize`, `FakeTensorMode`, wrapper subclasses and a
    non-strict `torch.export` at torch 2.6: the kernel read and wrote
    through the pointer and the interpreter died with an access violation;
  - `torch.jit.trace` and `make_fx` in real mode, with and without
    `pre_dispatch`, which recorded programs that replay stale memory,
    because the kernel's writes are not ops;
  - a `__torch_function__` subclass, returned as a plain Tensor, and a
    tensor with the negative bit set, such as `z.conj().imag`, folded with
    the wrong sign;
  - a tensor viewed from a byte buffer at an odd offset, as
    `torch.frombuffer(..., offset=1)` makes, whose misaligned pointer the
    kernel read through, which Rust leaves undefined;
  - `torch.vmap` under `torch.compile`, which raised.
  The kernel now runs only for a plain CPU tensor with non-null, aligned
  pointers, with no graph, tangent or negative bit, outside any tracer or
  dispatch mode; under `torch.compile` those checks run outside the trace,
  where they see the real tensors, and the tangent is asked only after the
  pointer read, since `unpack_dual` raises on a vmap tensor. The native entry
  point also refuses a null or misaligned pointer with `ValueError`. A plain
  tensor still takes the kernel, with the same bits as before, and compiled
  code still reaches it through a graph break, as in 0.6.0.
  `tests/test_forward_ad.py` and `tests/test_accel_eligibility.py` fail 230
  of their 258 accelerated cases on 0.6.0 at both torch ends, and their pure
  cases pass there, as they should, but for the one of the next entry.
- **Without the accelerator, a first call can be traced.** The bridge looked
  the accelerator up at the first call, and Dynamo cannot trace an import, so
  on an install without it `torch.compile(..., fullgraph=True)` and a strict
  `torch.export` of a function that calls `reconstruct` or `stitch` raised
  until an eager call had made the lookup. It now happens at import, which
  adds about a millisecond to it. Under `PATCHCRAFT_ACCEL=0` the extension
  still stays unloaded and the import only looks for its file, so an install
  without one records the absence and can trace a first call made after the
  variable is cleared. An extension that raises while it
  loads now counts as absent, as the bridge's docstring always said; 0.6.0
  raised from the first call instead.
  `test_without_the_accelerator_a_first_call_compiles_as_one_graph` fails on
  0.6.0 at both torch ends.

## [0.6.0] - 2026-10-11

A new `0.y` because `resize` gains a parameter, `antialias`, whose default
changes no call. With it comes a faster `stitch` under the uniform window,
bit-identical to the code it replaces. No returned value of an existing call
changes. The full suite passes on both code paths at the declared floor and
at the newest releases, and the 126,736-geometry sweep passes on both paths.

### Changed

- **`stitch` with the uniform window hands an overlapping grid to
  `reconstruct`.** Every weight is 1, so the weighted fold is the plain fold
  in the same order and the separable denominator is the count map, which is
  `reconstruct`'s arithmetic without the multiply by ones and the two window
  folds. Compared against the previous code through integer views: 996
  geometries of the sampled space, four float dtypes, signed zeros,
  infinities, NaN payloads and subnormals, outputs and gradients, both code
  paths, 0 differences. Against the previous code, interleaved and taking the
  median of 9 to 41 runs: 1.45 and 1.75 times faster on the pure path at
  3x512x512 and 3x1024x1024 and 1.06 at 3x2048x2048, where the fold dominates,
  and 1.31, 1.17 and 1.10 times with the accelerator. A non-overlapping grid
  takes the same path as before. The test that compared the two with
  `allclose` now compares bits, counts of 3 included.

### Added

- **`resize(..., antialias=None)`**, keyword-only, with the name, values and
  meaning of torchvision v2's `resize` and the default ADR 0004 recorded. With
  `True` the torch backend filters before a bilinear or bicubic downsample, as
  PIL always does. On the tests' noise image reduced by 4 it lands within
  1/255 of the PIL backend, where the unfiltered path is more than 20/255
  away, and it passes a third of the noise's standard deviation. For float
  tensors the output equals torchvision v2's `resize(antialias=True)` bit for
  bit; half precision is filtered in `float32` and cast back, as torchvision
  does, because torch has no antialiased half-precision kernel. Integer
  tensors are rounded and clamped as on every other path, where torchvision
  rounds `uint8` in its own fixed-point kernel, so the two can differ there.
  `None` and `False` leave the call to `F.interpolate` exactly as it was, so
  no existing call changes, and the flag is ignored where it means nothing,
  the other torch modes and the PIL backend, as torchvision ignores it. The
  filtered path uses PIL's bicubic kernel (`a = -0.5`) where the plain one
  uses torch's (`a = -0.75`), so it changes bicubic enlargement too, and the
  docs say it is for reducing. With the flag, resizing to the same size
  returns the input bit for bit. Removing the flag from either call site, or
  the half-precision promotion, fails the new tests.

## [0.5.7] - 2026-10-10

Integer images, end to end. `extract` takes every dtype at every dilation,
and `reconstruct` takes the five integer dtypes and returns them exactly in
every legal geometry, since integer sums do not round. Every float result is
unchanged: `extract`'s new single path is bit-identical to the one it
replaces. The full suite passes on both code paths at the declared floor and
at the newest releases, and the 126,736-geometry sweep, now with an integer
round trip, passes on both paths.

### Added

- **Integer images through `extract` and `reconstruct`, exact in every legal
  geometry.** These are steps 1 and 2 of ADR 0004, shipped together as the ADR
  requires. `extract` takes every dtype at every dilation, because it is now
  one strided window view and one copy for all of them: bit-identical to the
  `F.unfold` path it replaced for floats, and 3.9 times faster at dilation 2
  on 3x1024x1024. `reconstruct` takes `uint8`, `int8`, `int16`, `int32` and
  `int64` and returns each pixel's exact mean rounded half to even, the
  rounding `resize` already applies to integers. For patches from `extract`
  that mean is the pixel itself in every legal geometry, with no count-map
  rule, since integer sums do not round. Nothing overflows: up to `int32` the
  sum is taken in `int64`, and `int64` values are split by their pixel's count
  into a quotient and a remainder before they are added. `bool` and complex
  patches are refused with a `ValueError`, `stitch` stays float-only, and the
  accelerator leaves integers to torch. `tests/test_integer.py` checks the
  round trip over the sampled geometry space, all 126,736 geometries under
  `PATCHCRAFT_SWEEP_FULL=1`, for `uint8` and `int64`, and the mean of
  disagreeing patches against Python integers in every dtype; deliberately
  breaking the rounding or the accumulator fails 63 and 90 of its cases.

### Changed

- THEORY §1 and SCOPE §2.1 described `extract` as built on `F.unfold`, which
  had been true only at dilation above 1 since 0.3.0 and is not true at all
  now. Both describe the strided view and the copy. THEORY §9.1 and §9.2,
  GUIDE §3, USAGE §5, the three READMEs and ADR 0004 state the integer
  contract.

## [0.5.6] - 2026-10-10

A fix release. `torch.vmap` works again over `extract`, `reconstruct` and
`stitch`, which it had not since 0.5.0, and `tilings` returns `[]` for an
image smaller than the default minimum patch instead of raising. No other
returned value changes. The full suite passes on both code paths at the
declared floor (Python 3.12, torch 2.6.0, numpy 1.26.0, pillow 10.1.0, Rust
1.82) and at the newest releases (Python 3.14, torch 2.14.1, numpy 2.5.4,
pillow 12.3.0), and the 126,736-geometry exactness sweep passes on both paths.
The rest is documentation, a CI job that now holds the floor to that claim,
and the CI actions moved to Node 24.

### Added

- `docs/PAPER/`, the scaffold of an article on computing a mean whose every
  intermediate stays in the input's domain, drawing on PatchCraft's
  patch-grid mean: outline, formal statements with proofs, measurements with
  the scripts that reproduce them, and checked references. It is not
  documentation of the library and does not ship: `MANIFEST.in` prunes it and
  `tools/check_dist.py` fails a release that carries it.
- **CI tests the declared floor, not only the newest versions.** A new job
  builds the extension with Rust 1.82 and runs the whole suite on both code
  paths at Python 3.12, torch 2.6.0, numpy 1.26.0 and pillow 10.1.0, the
  oldest versions `pyproject.toml` and `Cargo.toml` accept that install on
  3.12; until now the floor was a claim no job exercised. The lock moves to
  the newest runtime releases (torch 2.14.1, torchvision 0.29.1, numpy
  2.5.4), so the other jobs test the top of the range; the development tools
  stay pinned. The first run at the floor found one claim that held only at
  the top: `extract` on an integer tensor raises torch's own error, which is a
  `RuntimeError` at torch 2.6 and its subclass `NotImplementedError` in newer
  releases, while the test, THEORY §9.1 and the PyPI page named the subclass.
  They now name what holds across the range.
- ADR 0005 is recorded in the ROADMAP as the 1.1 candidate, not scheduled.
- ADR 0005 (`Proposed`) records how a grid that does not cover the image
  would be padded, borrowed rather than designed: kornia's auto-padding on the
  way in and unpadding on the way back, MONAI's `padding_mode` with `F.pad`'s
  values, the padding split between both sides, and `None` as the default
  that changes no call. Nothing is implemented. The survey and the
  measurements behind it are in `docs/STUDIES/2026-10-10-border-policy.md`,
  reproduced by `tools/compare_border_strategies.py`.
- **THEORY §2.6 states the operator behind `reconstruct` and `stitch`.**
  `extract` is a selection matrix `U`, the fold is `Uᵀ`, `UᵀU` is the count
  map, `reconstruct` is the least-squares inverse `(UᵀU)⁻¹Uᵀ` and `stitch` the
  window-weighted one, the same weighted overlap-add that inverts an STFT.
  `tests/test_operator.py` pins each statement on both code paths. GUIDE
  gains three recipes built on it, run against 0.5.5: what averaging does to a
  per-patch quantization (§2), a filter applied per tile with a halo, which
  comes back bit-identical to the whole-image filter (§5), and the padded
  round trip for a frame no tiling covers (§6). Section 6 used to rule
  padding out because it puts pixels the frame never had into the edge
  patches; it now offers it with that cost stated.

### Fixed

- **`torch.vmap` works again over `extract`, `reconstruct` and `stitch`.** The
  documentation names vmap as one of the three ways to batch (README, SCOPE,
  USAGE, THEORY §0 and §9.1), and since 0.5.0 it failed on most calls: `extract`
  at every geometry without dilation and `reconstruct` at `stride ==
  patch_size` asked the tensor for its storage to guard against aliasing, which
  a vmap batched tensor does not have, and with the accelerator every
  overlapping `reconstruct` and `stitch` failed reading a data pointer. Both
  guards are now an unconditional clone, which is the one copy those paths
  always made, and the accelerator treats a tensor without storage as
  ineligible and hands it to the torch path, as its docstring already said.
  Bit-identical to 0.5.5 on ordinary calls in 144 comparisons per path,
  including the degenerate geometries the guard existed for, with no output
  sharing memory with its input and no change in time. `tests/test_vmap.py`
  pins vmap to a plain loop bit for bit, on both paths and in four dtypes; 70
  of its 114 cases fail against 0.5.5. The test helper `bit_equal` gained
  bfloat16.
- **`tilings` returns `[]` for an image smaller than the default minimum
  patch.** A one-row image raised `min_patch_size (2) > max_patch_size (1)`,
  blaming a bound the caller never passed, while THEORY §9.6 accepts any
  positive shape and an explicit bound that excludes every patch already
  returned `[]`. An explicit `max_patch_size` below `min_patch_size` still
  raises. The docstring no longer promises at least one entry, which was false
  for both cases.

### Changed

- **CI actions moved off Node 20**, which GitHub has deprecated and was
  forcing onto Node 24: `actions/checkout` v5, `astral-sh/setup-uv` v7,
  `actions/upload-artifact` v6, `actions/download-artifact` v7 and
  `softprops/action-gh-release` v3, each the first major on Node 24 rather
  than the newest. Every input the workflows pass exists in those versions.
- **USAGE walks a 4×4 image through every call.** Its sections now show
  the pixels, not only the shapes: the patches `extract` returns and their
  order, where each patch lands in `reconstruct`, the per-pixel mean when
  patches disagree, the step `uniform` leaves and the ramp `hann` and
  `gaussian` make, an LR patch beside its HR patch in `pair`, a resize down
  and back up, and the one patch `per_patch_mse` singles out. Every example
  runs as a doctest. GUIDE §1 shows the uncovered band on a 5×5 count map, and
  GUIDE §4 shows the count map beside the pixels that come back different.
- GUIDE §4 still gave the old reason for the exactness rule, that division by
  a power of two is exact; it now gives the corrected one, as the other pages
  do since the entry below.
- **The stated reason for the exactness rule is corrected.** The pages said the
  round trip is exact because dividing a float by a power of two never rounds.
  That leaves out the sum: k equal values added one at a time and divided by k
  come back exact for k = 2 and 4, and for k = 8 they do not, since 3x, 5x, 6x
  and 7x round (3,914,684 of the 8,388,608 float32 values in [1, 2) fail,
  `python docs/PAPER/experiments/float_mean.py`). The rule itself stands,
  because a coverage of three on either axis puts a 3 in the map, so over all
  126,736 legal geometries a map of powers of two holds only 1, 2 and 4. The
  READMEs, THEORY §1, the `reconstruct` docstring, ADR 0003 (with a dated
  correction) and the outreach sources now give that reason.
- Exact inside the rule means equal as values, which is what `torch.equal`
  checks, and THEORY and the `reconstruct` docstring now say so: the fold sums
  into `+0.0`, so on an overlapping grid a `-0.0` comes back `+0.0` and a NaN
  may change its bits. Both paths do the same, and a test now pins it, which
  `torch.equal` could not.
- THEORY §9.2 said promotion cut the bfloat16 error from 9.3e-03 to 1.9e-03.
  Those two numbers measured the input's cast from float32, not the library:
  on data drawn in bfloat16 the native fold misses by 7.8e-03 and the promoted
  round trip returns the input bit for bit, at counts 3, 6 and 9. THEORY,
  GUIDE and the code comment now say so, and a test pins it.
- THEORY §2 and §2.5 and USAGE §5 described the `reconstruct` and `stitch`
  implementation from before 0.5.0 (a second fold of ones, a floor on every
  denominator). They now describe the closed-form count map, the separable
  window denominator and the non-overlapping rearrangement. USAGE §5 checks
  the overlapping round trip with `torch.equal` instead of `torch.allclose`.
- THEORY §9.6 said `tilings` returns a sorted list. Its order is patch size
  ascending with the exact tile first, which `sorted()` does not give, and a
  test now pins it.
- The accelerator parity tests compare bits instead of `torch.equal`, and
  include `stride == patch_size`, where hann and gaussian still fold now that
  uniform takes the fast path.
- Errata for 0.5.5, whose entry says it "changes no bit": that holds for
  returned values in eager mode. Under the uniform window at `stride ==
  patch_size`, derivatives pass a `-0.0` or a signaling NaN through unchanged
  and `torch.compile` folds the `+ 0.0` away; the code comment now says so.
- **Documentation that said more than the code does.** GUIDE called hann the
  cheapest window, where on an overlapping grid the three cost the same; GUIDE
  and the PyPI page said `extract` hands every tensor to `F.unfold`, where only
  an integer one goes there; PERFORMANCE said 25 runs where the benchmark
  takes 15; GUIDE's two bound figures now read as the measured misses inside
  the `(k+1)·eps·|v|` bound, with the shape of the fp16 example stated.
  FOCO-1.0 freezes values rather than bits, the bound rather than "1 ULP",
  and 20 names. CONTRIBUTING and AGENTS name the three version strings a
  release bumps, STATUS among them. The CITATION abstract no longer carries
  development history, and the BibTeX author reads `Marques de Souza`.
- `tools/compare_exactness_rules.py` also reports the worst miss outside the
  rule: 19.0 ULP in float32, at `(h, w, ph, pw, sh, sw) = (18, 23, 9, 9, 1,
  1)`, on a pixel covered 81 times. CI's ruff step checks `tools/` as well.
- Outreach: a news source dated 2026-10-10 carries the 0.5.5 table, and the
  2026-09-04 one stays as the record of 0.5.4. The articles follow it, scope
  the 19 ULP figure to the geometry that produced it, and say where each path
  was executed instead of calling the GPU path correct. The post no longer
  says `extract` validates the geometry, the MNIST page states when each of
  the three problems appears, and every reproduction block clones the
  repository, since the wheel carries neither `tools/` nor `tests/`.

## [0.5.5] - 2026-09-26

A performance release that changes no bit. Every change to `src/` below was
compared against the 0.5.4 code through integer views, so that `-0.0` and
`+0.0` or two NaN payloads count as different: 53,716 cases over 1,382
geometries, four float dtypes, both code paths and gradients, with 0
differences. The full 126,736-geometry exactness sweep passes on both paths.

### Changed

- **`stitch` builds its window denominator without a Python loop.** The
  1-D window fold ran one iteration per stride residue, six tensor operations
  each, and that loop dominated `stitch` at every size once the numerator was
  accelerated. All residues are now one cumsum over a `(m, step)` view of the
  zero-padded kernel, which scans each residue in the same order, so the
  output is bit-identical: 0 differences against the previous code over
  38,696 cases, covering three windows, four float dtypes, both code paths and
  gradients. Accelerated `stitch` is 2.7x to 5.1x faster at 512x512 and 1.2x
  to 1.4x at 2048x2048; on the pure path `F.fold` still dominates at 2048.

- **`reconstruct` builds its count map with fewer operations, and both
  `reconstruct` and `stitch` divide in place.** The suffix ramp of the
  closed-form count map is the prefix ramp reversed, a square grid reuses the
  H axis for W, and the outer product is taken in the accumulation dtype,
  where multiplying two small exact integers rounds their exact product once,
  as casting the int64 product did. The numerator and the denominator are
  fresh tensors each function owns, so the final clamp and division no longer
  allocate. Bit-identical: 0 differences over 13,820 `reconstruct` and 38,696
  `stitch` cases, and the caller's patches are never mutated or aliased.
  Accelerated `reconstruct` is 1.15x to 1.26x faster, and one call at
  3x2048x2048 with patch 64 and stride 32 allocates 64 MiB instead of 177
  (`stitch` hann: 65 instead of 128).

- **`tilings(allow_overlap=True)` visits only the strides that can work.** A
  stride covers both axes exactly when it divides `h - p` and `w - p`, that
  is when it divides their gcd, so the loop runs over the divisors of the gcd
  instead of over every stride below the patch size. The output is the same
  list in the same order: identical in 9,530 cases, every shape from 1x1 to
  69x69 in both modes plus larger ones, and `paired_tilings`, which builds on
  it. 22.8 to 7.3 ms at 512x512, 91 to 9 ms at 1080x1920, 699 to 17 ms at
  4000x3000.

- **`stitch` with the uniform window skips the fold on non-overlapping
  grids.** There the fold adds each value, times 1, into a zero-filled buffer
  and divides by a count of 1, which is `0.0 + x`: the value itself, except
  that `-0.0` comes out as `+0.0` and a NaN comes out quiet. The new path
  rearranges the patches and adds `0.0`, which reproduces exactly that; a bare
  rearrangement would have kept `-0.0`, a difference `torch.equal` cannot see
  and an integer-view comparison can. Bit-identical in the full comparison
  and in a dedicated check of zeros of both signs, NaN payloads, infinities,
  extremes and subnormals, and pinned by a new test against `F.fold` itself.
  3.4x to 58x faster depending on size: 146 to 9.4 ms on the pure path at
  3x2048x2048 with patch 32.

- docs/PERFORMANCE.md is re-measured on the code that ships, twice, agreeing
  within about 10%. The accelerator's range over the published table is now
  5.8x to 16.5x, against 2.6x to 14x at 0.5.1; the low end moved most, since
  accelerated `stitch` at 512 went from 6.3 to 3.0 ms. The thread sweep behind
  "the gain is algorithmic" was re-run as well: the pure path at 2048 takes
  448 ms at 4 threads and 390 at 36, no better than at 8.

- **The manual, the usage page and the three READMEs no longer carry
  development history.** Sentences about what an earlier version did, what a
  first audit found or what used to be printed moved out; where an old
  measurement is the argument for the current rule it stays, in the present
  tense. GUIDE §8 is now "Where this applies today", and each of its items says
  what a reader should do (on GPU it works and does not accelerate; on macOS and
  aarch64, compare once against `PATCHCRAFT_ACCEL=0`), instead of listing what
  the project has not done. The old anchor is updated everywhere it was linked.

- The README tagline read "Encode one image into patches, decode it back",
  which invited the compression reading the page then had to head off. It now
  says "Cut one image into patches, and put it back together", followed by one
  sentence on what a patch is for.

- GUIDE's hann figure against the model's own patches read 27.14 dB and prints
  27.15 dB on both code paths; the page now quotes what the code prints.

- `tools/make_outreach_figures.py` lost 301 unreachable lines left from
  earlier layouts, with every generated file byte-identical before the later
  edits. Every caption that states a result is now checked against it before
  it is drawn, including the refusal at stride 20 and the exact round trip at
  32 and 16. The MNIST grid is drawn at display scale instead of into the
  digit's pixels, where it hid more than a third of a 28x28 image, and the
  patch shown alone is outlined in it.

### Added

- `tools/compare_exactness_rules.py` measures the exactness rule against the
  obvious looser one, keeping the largest coverage count at 4 or below, over
  the 126,736 geometries `tests/test_exactness.py` enumerates, with the round
  trip on five seeds as ground truth. The power-of-two rule makes no false
  promise and withholds none; `k_max <= 4` promises exactness on 13,870
  geometries that do not come back exact. The outreach article quoted an
  earlier sweep of 14,969 rectangular geometries from a lab script that is not
  in the tree, so no command reproduced it; it now cites this one.

### Fixed

- docs/PERFORMANCE.md and `tools/benchmark.py` said non-overlapping geometries
  never reach the fold. At 0.5.4 that held for `reconstruct`, which has a
  closed-form path at `stride == patch_size`, and not for `stitch`, which
  folded at every geometry: about 144 ms on the pure path at 3x2048x2048 with
  patch 32, where `reconstruct` returned the same bits in about 6 ms. This
  release gives `stitch` that path under the uniform window, and both texts
  now say which windows still fold and why.

- `metrics.py` claimed no allocation beyond the difference and, in a comment,
  that the in-place subtract avoids a float64 copy of `b`. Measured with the
  torch profiler, `a.to(float64).sub_(b)` with `b` in float32 allocates a
  float64 temporary of `b` first, doubling the largest allocation from 188 to
  375 MiB on 94 MiB of input. The comment and the module docstring now say
  what happens; the code is unchanged.

- CONTRIBUTING placed the `WeightKind` paragraph between "what each digit is
  for here:" and the table the colon announced, and its errata repeated two
  worked examples word for word. MAP and CONTRIBUTING counted five issue forms
  where there are four, called all-closed 1.0 blockers "still in the way", and
  listed neither generator in `tools/`. STATUS still called the `Cache` fix
  unreleased after 0.5.4 shipped it.

## [0.5.4] - 2026-09-04

### Fixed

- **13 of the 25 resample-mode x integer-dtype combinations raised a raw torch
  error** instead of resizing. THEORY §9.4 accepts any integer tensor on the
  `torch` backend and promises interpolation in float with round + clamp on the
  way back, unconditionally. `_resize_torch` guarded the promotion with
  `mode in {"bilinear", "bicubic"}`, so an integer tensor reached
  `F.interpolate` unpromoted under `nearest`, `area` and `nearest-exact` and
  surfaced `NotImplementedError: "adaptive_avg_pool2d" not implemented for
  'Int'`, naming an internal op the caller never called. The outbound half of
  the same function already did the right thing for every integer dtype with no
  condition on the mode, so only the inbound guard was ever wrong.

  The suite could not catch it because the two parametrizations that would have
  never crossed: `test_torch_accepts_all_resamples` sweeps all five modes on
  `torch.rand`, and every integer test used the default mode. The regression is
  that crossing, 50 cases, plus the upsampling direction because `area` is
  `adaptive_avg_pool2d` and behaves differently going up.

  Fixing it by promoting everything through `float32` would have traded the
  loud error for the silent truncation this library exists to prevent, so the
  promotion width is now derived from the dtype's range: the narrowest float
  that represents it exactly, `float32` for `uint8`, `int8` and `int16` and
  `float64` for `int32`. That mirrors `patchcraft.metrics`, which already
  promotes to `float64` for the same reason. **This also fixes a silent defect
  that predates the one above**: on the bilinear path an `int32` tensor was
  already being promoted through `float32`, so `2**24 + 1` came back as
  `2**24`. Measured on 2026-09-04, on every mode. `int64` remains the one dtype
  no float covers, and §9.4 now says so rather than implying otherwise.

- **`Cache("~/cache")` created a directory literally named `~`** in the working
  directory instead of using the home directory. `Path(root)` was used without
  `expanduser`. Every established library expands and then stops: verified that
  `torch.hub.set_dir` calls `expanduser` and validates nothing, that pytest's
  cacheprovider does not validate, and that pip passes `--cache-dir` through.
  `Cache` now does the same one thing they do.

  The question that found this was whether to reject a `namespace` containing
  `..`. The answer is no, and the reason is the owner's: it is not this
  library's job to invent path security, and no library in the ecosystem does
  it. What it was missing was the one thing they all do. `SECURITY.md` and
  THEORY §9.5 now say that the path is the caller's and that only `~` is
  expanded.


### Added

- The rule that produced the two rescopings is recorded as invariant I10 in
  `AGENTS.md`: an ADR carries the choice, not the research behind it. Before
  writing one, split what is determined from what is chosen and keep only the
  second; if the chosen part comes out empty it was a finding, and a dated
  study is where it goes. Both ADRs written this month failed it on the first
  draft, in the same way, and both were caught by the owner asking what the
  document was for. `docs/ADR/0001` and `0002` were checked and do not have the
  problem: they are context, decision, consequences and alternatives, at a
  hundred lines each.
- **ADR 0004 separates what is determined from what is chosen, and what is left
  is nothing.** The owner's point settled the first half: naming is a fact about
  the ecosystem the caller already imports, not a preference of this project,
  and choosing by taste would be a guess made permanent by a frozen surface. So
  the three names are stated as determined by precedent, verified on 2026-09-03
  against the installed libraries: `numpy.sum` and `torch.sum` take `dtype=`,
  `torch.div` takes `rounding_mode=` and documents exactly `None`, `"trunc"` and
  `"floor"`, both `interpolate` and torchvision's `resize` take `antialias=`,
  and `numpy.ufunc.accumulate` exists, which is the collision that rules out
  `accumulate=`.

  That narrowing left one apparent question, whether to add the knobs before the
  1.0 freeze or after, on the stated ground that afterwards each costs a minor
  release. Applying I10 to it dissolved it, because the premise is false: every
  one of these is a keyword-only argument with a default, so adding one is
  additive and can never be a major, and `reconstruct` has no positional-only
  parameters to make the order matter. Nothing about adding one later is harder
  than adding one now. With the premise gone, YAGNI, the absence of any external
  consumer and Strata §9's default verdict all point the same way, and the ADR's
  own table had already marked every knob "after 1.0" before the question was
  written on top of it. The document now records a design that is not built, and
  stays `Proposed` because none of it is implemented rather than because
  anything is pending.
- `docs/STUDIES/2026-09-03-precision-measurements.md`. ADR 0004 was carrying
  its own evidence, which made a 227-line document that read as a lab notebook
  where a decision was wanted. The measurements moved here, the ADR kept the
  decision, the names and the order, and it is 176 lines. Each measurement now
  says what it settled, so a number can be checked without reading the argument
  that used it.

### Changed

- **ADR 0004 step 0 is done**, which the ADR names as the only item that must
  land before 1.0: the `reconstruct` docstring's "widening the dtype does not
  help" now says *input* dtype, and that widening the accumulator does help,
  with the measurement. It was the one live site; earlier counts of seven
  included historical and study files that are not edited.
- **`WeightKind` is declared an open set** in the GUIDE symbol table and in
  CONTRIBUTING's versioning policy. The choice was made and pinned by test long
  ago; what did not exist was the sentence a consumer reads before writing an
  exhaustive `match`.
- Four one-line corrections found by the 2026-09-04 audit: FOCO §1 counted
  "four things" over a list of five; MAP and CONTRIBUTING said ten invariants
  after I10 made it eleven; AGENTS.md claimed both rescoped ADRs "shrank by a
  third" when ADR 0003 grew; and `tilings`' docstring promised an ordering by
  `(patch_size, stride)` that the function does not produce. The docstring now
  states the measured order (patch size ascending, exact tile first within each)
  rather than the function changing, because nothing depends on the order and
  a change would be behaviour.
- **ADR 0003 is accepted, after being rescoped to what it actually governs.**
  Its first draft decided two things at once: a rule about how an exactness
  claim is written, and a three-letter vocabulary plus naming policy for six
  transforms that were under consideration. A month later the rule was
  governing the code and the vocabulary had been used nowhere: `R1`, `R2` and
  `R3` appear in no docstring, no contract section and no page a reader opens,
  and none of rotation, flips, padding, DCT, quantization or dithering shipped.
  What is now accepted is the rule, that an exactness claim is declared per
  regime with a condition the caller can evaluate before calling, with the four
  measured regime axes in its body including the accumulator amendment from
  ADR 0004. The vocabulary is deferred until the first transform that needs it.
  The document also states plainly what its title had obscured: inexact
  operations are not restricted, since `resize` and windowed `stitch` are
  exactly what users come for, and what is forbidden is a docstring implying an
  exactness the operation does not have.


## [0.5.3] - 2026-09-03

### Added
- `docs/STUDIES/2026-09-03-strata-conformity.md`, a review of this repository
  against Strata v1.2.2. Its §9 bounded the review before it bounded the
  project: name the genre and apply its standard, and take no change as the
  default verdict unless a defect pays for the fix. The genre is a library, so
  the standard is tests, packaging and CI. The finding is conformance, one gap
  and one piece of debris. The gap is the absence of a DOI, which is the only
  item missing from the publishing pattern and cannot be applied to releases
  already out. The debris was a stale `.pytest_cache`, removed, with the
  redirect verified to hold.



- `STATUS.md`, the snapshot: what is released, what is unreleased, and who each
  open item waits on. Writing it surfaced that `docs/FOCO-1.0.md` still listed
  B1, B2, B3 and B6 as open although all four were closed in 0.5.0, the same
  bookkeeping gap B5 had. Each is now recorded with what closed it, verified
  rather than assumed: the retracted predicate survives only in the phase spec
  and in the blocker's own text, the falsification suite enumerates 126,736
  geometries, the surface is pinned with `inspect.signature`, and `tilings`
  returns 73 specs with one whole-image entry and none labelled `overlap`.
  B4 is the only blocker still open.
- `AGENTS.md`, the canonical agent-facing guide, and a thin `CLAUDE.md` that
  points at it rather than duplicating it. Its ten invariants are the ones this
  repository actually enforces, and each names the incident it came from: the
  predicate published and retracted, the benchmark that measured the opposite
  of what it claimed because `uint8.sum()` promotes silently, the 269 MiB of
  Rust build output that lived in the tree, and the machine path once committed
  to `pyproject.toml` that created a literal `Z:\caches\pytest` directory on
  Linux. `AGENTS.md` ships in the sdist; `CLAUDE.md` does not, having no reader
  there.
- Issue forms and a pull-request template. A report about this library is
  irreproducible without the geometry, the dtype, the torch version and
  `accel_available()`, so the forms make those required rather than suggested,
  and every bug form asks whether the behaviour survives `PATCHCRAFT_ACCEL=0`,
  which is the one answer that separates the native kernel from the library.
  "Wrong numeric result" is a form of its own, because a wrong number is a
  first-class defect here. The PR template asks whether a returned value moved
  and offers the four answers the versioning rule distinguishes.
- `SECURITY.md`. It names the real edges instead of being boilerplate: the
  native kernel writes through raw pointers and trusts the geometry the Python
  side validated, which is the sharpest thing in the library; `Cache` joins its
  `namespace` straight into a path, so a namespace derived from untrusted input
  escapes the root; nothing in the shipped package opens a network connection;
  and image decoding happens in Pillow before this library sees anything. It
  also says what is not a security issue here, because a wrong numeric result
  belongs in a public issue with its measurement.
- `CODE_OF_CONDUCT.md`, Contributor Covenant 2.1, taken verbatim from the
  source repository rather than retyped.
- `MAP.md`, one page of wayfinding: an annotated tree of the repository and a
  want-to/go-to table. It follows the shape the sibling projects use, and it
  opens by saying what the repository actually is, which is 20 public names
  over eight modules plus the evidence that they behave as documented. Every
  link and anchor in it is checked, and every path it names exists.
- `.pre-commit-config.yaml`, running the gates CI runs. `ruff-format` is
  deliberately absent: the project has never used it and adopting it would
  reformat 36 of 65 files in a commit that changed no behaviour. Two things
  surfaced while wiring it up. `docs/FOCO-1.0.md` had no trailing newline, now
  fixed with the file's own CRLF rather than a bare LF, which is a mistake the
  `mixed-line-ending` hook caught on the first attempt. And on a machine with a
  global `core.hooksPath`, `pre-commit install` writes a hook git then ignores,
  so it is inert without saying so; `CONTRIBUTING.md` gives the one command
  that tells you which case you are in.
- `CITATION.cff`, validated against Citation File Format 1.2.0, so GitHub shows
  the "Cite this repository" button and the metadata has one authoritative
  home. It ships in the sdist. The BibTeX entry in GUIDE section 9 stays,
  because `cffconvert`'s generated form drops the version and emits a
  placeholder key, but the `.cff` is now the source and the release checklist
  moves both. A test pins its version against the newest released section of
  this file, since comparing it to `patchcraft.__version__` cannot work in a
  checkout, where setuptools-scm resolves a development version.

### Changed
- **`docs/USAGE.md` is executed instead of transcribed, which closes the last
  1.0 blocker.** The page claimed eighteen public names when there were twenty
  and had spent three releases describing an API that had moved, and the script
  that once generated it was never tracked, so it could not be regenerated.
  Making the page run in place is the durable fix: `tests/test_docs_usage.py`
  collects it as a doctest, so a stale line fails CI rather than misleading a
  reader. Only five outputs were genuinely wrong; the other eight failures were
  formatting, where the output touched the closing fence and doctest read the
  fence as expected text. `ELLIPSIS` and `NORMALIZE_WHITESPACE` are enabled in
  `pyproject.toml` so the page may still elide a temp path or wrap a long repr
  for the reader. The version literal is gone from it: the version comes from
  the git tag, so any literal is wrong the moment it is written.

### Fixed
- **THEORY §9 justified promoting `bfloat16` with a fact that is false of it,
  and §9 is the arbiter of the contract.** Both half formats were promoted to
  a `float32` accumulator citing `float16`'s finite maximum of 65504. Only
  `float16` overflows there: on the documented case its numerator reaches
  `inf` in 144 of 256 pixels, while `bfloat16` carries `float32`'s exponent
  and peaked at `9.0112e+04` against a finite maximum of `3.390e+38`. What the
  promotion buys `bfloat16` is precision, since it has 8 mantissa bits to
  `float16`'s 11, and on ordinary [0, 1] data it cut the maximum error from
  `9.262e-03` to `1.935e-03`. §9.2 now carries one entry per format with the
  measurement behind each, and the two docstrings and GUIDE section 4 say the
  same. Two tests pin it.
- Closed blocker B5 in `docs/FOCO-1.0.md`. The contradiction it named, §9.2
  accepting the half-precision promotion in one list and excluding it as out
  of scope eight lines below, had already been removed in 0.3.0 and never
  recorded. Checking that is what surfaced the `bfloat16` error above.

## [0.5.2] - 2026-09-03

### Fixed

- **`stitch(weight="hann")` corrupted the corner band of every patch of 99 or
  more.** The denominator was floored by an absolute `clamp(min=1e-6)` whose
  comment called it a defensive no-op. It was not: the 2-D hann corner weight
  is `(pi/(n+1))**4`, which crosses below `1e-6` at patch 99, so the corner
  band was divided by the floor rather than by the real weight. Measured at
  640x640, patch 256, stride 128: maximum error 0.94 on data in [0, 1] and 960
  wrong pixels, identical in float64 because the constant and not the precision
  was the cause. The floor is now `finfo(dtype).tiny`, the model already used
  in `metrics.py`, which never reaches a legitimate weight: the smallest 2-D
  hann corner even at patch 1024 is 8.8e-11. THEORY 9.9 claimed no covered
  pixel is zeroed by the window, which was true of the window and false of the
  result.
- **`reconstruct` returned a view aliasing the caller's patches on a
  single-patch grid.** Writing to the patches afterwards changed an image the
  function had already returned, measured as 0.744 becoming 99.0. `extract`
  guards the mirror image of this case and `reconstruct` did not.
- **`resize(..., backend="pil")` raised a raw `RuntimeError` on `int8`.** The
  inbound `clamp(0, 255)` was applied in the input dtype, where the bound 255
  is unrepresentable, so torch raised `value cannot be converted to type
  int8_t without overflow` before clamping anything. Every integer dtype now
  works on both backends, and THEORY 9.4 gained the row for integer tensors on
  the PIL backend, which it had never specified.


### Removed

- The agentic workflow's leftovers. `.superpowers/` at the repository root
  held 62 files of review diffs and task-progress notes, hidden from
  `git status` by a nested `.gitignore` containing `*`, so it sat in the tree
  unseen and reached the 0.5.0 sdist. The three implementation plans under
  `docs/superpowers/plans/` were 4527 lines of checkbox task lists addressed
  "For agentic workers", and they shipped to PyPI inside every sdist.

### Added

- `docs/ADR/0004-precision-and-effort-parameters.md`, in `Proposed` status: names the
  precision policy the library already applies in five places, and designs an `effort=`
  preset under the constraint that it may change speed and memory but never a returned
  value. Nothing is implemented; the ADR records the design, the effort per step and the
  order. It amends ADR 0003 on one measured point, that the exactness predicate is a
  property of the geometry and the accumulator rather than of the geometry alone.
- `outreach/`, material for presenting the project publicly, in the shape the
  sibling projects use: a dated news source at the root and one subfolder per
  channel, with the rule that no channel text changes before the source does.
  It publishes no new measurement, and it is pruned from the sdist.

### Changed

- The three design specs that were under `docs/superpowers/specs/` moved to
  `docs/design/`. They are the record of what was measured before each phase
  was built, including the spike table that rejected `conv_transpose2d` and
  `index_add_` before the Rust kernel was written, and Amendment A, which
  `tests/test_exactness.py` cites for the per-pixel error bound.
- The sdist is 264 KiB where it was 316 KiB.
- Nothing ephemeral is kept in the project folder any more. `accel/target`
  had reached 269 MiB of Rust build output, and `dist/`, `.pytest_cache` and
  `src/patchcraft.egg-info` were accumulating alongside it. The caches are
  now redirected by user-level environment variables, joining the ones this
  machine already had for uv, ruff, mypy, pip and `__pycache__`, and
  `CONTRIBUTING.md` records the convention and why it is not committed here.
- `.vscode/settings.json` stays tracked and is pruned from the sdist instead.
- **The versioning rule was self-contradictory and is corrected.** One row said
  an output value change is a `0.Y.0`, the next said a fix is a `0.y.Z`, and a
  bug fix satisfies both, so the table made every fix a minor and left patch
  releases unable to fix anything. It also contradicted the project's own
  history: `0.2.1` changed `stitch(weight="hann")` output for every geometry
  and shipped as a patch. The rule now turns on whether the contract moved or
  the implementation stopped violating it, which sorts `0.2.1`, `0.3.0`,
  `0.5.0` and `0.5.2` correctly. `CONTRIBUTING.md` carries the rule with those
  four worked, and GUIDE section 8 item 6 no longer cites a patch release as
  an example of what only a minor may do.
  Its `${workspaceFolder}/.venv` path is not broken: `.venv` is a directory
  junction to the real environment outside the tree, so the setting resolves
  and is portable to any checkout following the same convention.

## [0.5.1] - 2026-09-02

> Numbered `0.6.0` while it was being built. Corrected before release: the
> middle digit is the compatibility boundary, and this release changes no
> signature, no name and no output value. See the versioning policy and its
> errata in [`CONTRIBUTING.md`](CONTRIBUTING.md).

### Changed

- **The native accelerator ships inside this wheel.** It was going to be a
  second PyPI project, `patchcraft-accel`, reached through
  `pip install patchcraft[accel]`. That project was never published and now
  never will be. A release produces one sdist and six wheels for the single
  `patchcraft` project: five tagged `cp312-abi3-<platform>` with the Rust
  kernel compiled in as `patchcraft._accel_native`, and one `py3-none-any`
  for every other platform. Installers prefer the most specific compatible
  tag, so `pip install patchcraft` picks up the accelerator where one exists
  and the pure wheel everywhere else, with no extra to remember. The pattern
  and its universal fallback follow `coverage`, which publishes the same two
  shapes for one version.
- The `accel` extra is removed. Nothing depended on it, because it never
  reached the index.
- The accelerator is now on by default where a wheel carries it, rather than
  opt-in. The two paths are bit-identical by test, and `PATCHCRAFT_ACCEL=0`
  still forces the pure one at runtime.
- Build backend moves from hatchling to setuptools with setuptools-rust, which
  is what makes one project able to emit both shapes of wheel. `setup.py`
  holds the single decision, driven by `PATCHCRAFT_PURE_PYTHON` and
  `PATCHCRAFT_REQUIRE_EXTENSION`; everything else stays declarative in
  `pyproject.toml`. Installing from the sdist compiles the extension when a
  Rust toolchain is present and degrades to a pure install when it is not.
- License metadata follows PEP 639: the SPDX expression `MIT` with
  `license-files`, and the superseded `License :: OSI Approved` classifier is
  gone. setuptools rejects carrying both.

### Added

- **The version comes from the git tag.** `setuptools-scm` derives it at build
  time, so no file in the source states a version, the release procedure loses
  its bump step, and a tag and a release can no longer disagree.
  `patchcraft.__version__` still works: the build writes a generated
  `_version.py` that `__init__.py` imports, which costs nothing at import time,
  with `importlib.metadata` as a fallback for a tree that was never built.
  Measured before choosing: `importlib.metadata` alone was the wrong default,
  because it took 56 ms on first call and reported a stale version in an
  editable install.
- `docs/PERFORMANCE.md`, which is where the accelerator's measurements live.
  It carries the test machine, the versions, the date, the reproduction
  command and what the numbers do not say, and its table is pasted from
  `tools/benchmark.py --markdown` rather than retyped.
- The Rust kernel is now always built in release mode, including in an
  editable install. It was following the build command, so a development
  checkout compiled a debug kernel: measured here, that turned a 14x speedup
  into 2.1x, which made local benchmarks meaningless and made the accelerated
  CI job exercise code no user runs.
- `patchcraft.__version__` is re-exported explicitly, so `mypy --strict` in a
  consuming project still accepts it. Moving it out of a literal and into an
  import had quietly made it an implicit re-export, which strict mode rejects.
- `tools/benchmark.py` measures the accelerated fold against the pure one and
  refuses to report a timing unless the two results are bit-identical. The
  numbers in the documentation come from it, and it is the reproduction
  command they cite.
- Every build checkout uses `fetch-depth: 0`. The default shallow clone hides
  the tags, and setuptools-scm's fallback for that is a silent
  `0.1.dev1+g<sha>`, a version that walks backwards rather than an error.
- `tools/check_dist.py` grew `--expect-version` and `--require-universal`, and
  it now rejects any artifact carrying a local version segment. PyPI refuses
  those on upload, so this turns a late and confusing server-side rejection
  into an early local one. It also fixes a bug in the job that checks the
  native wheels, which demanded a universal wheel that job never has.
- Linux aarch64 wheels, which the previous four-target matrix did not cover.
- `tools/check_dist.py`, run before every upload. It fails the release if a
  platform wheel lost its extension, which `optional=True` would otherwise
  let through as a silently slow wheel, or if the universal wheel gained one.
- The versioning policy now names the resolver rule it follows, which is that
  `0.y` is the compatibility boundary in Cargo, npm and PEP 440 alike, and it
  carries an errata for the two releases numbered before the rule was written.
- Version numbers are gone from the documentation surface. The three cover
  pages carry none at all, since the PyPI badge already shows the current
  release, and the manual keeps only the one the citation entry needs. The
  release archaeology those pages used to recite lives here, and the rest is
  in the git history.
- `MANIFEST.in`, which puts `accel/` in the sdist so the source path can build
  the extension, and keeps `lab/`, `.superpowers/` and cargo's `target/` out.

- **Corrected: the hand-rolled and library tile-and-blend results are not
  bit-identical.** The three cover pages and GUIDE section 1 claimed they were,
  and the GUIDE block asserted it. Re-measured: they agree to 1.17e-05 on a
  value in [0, 1], differing on 24500 of 49152 elements. The cause is the 0.3.0
  separable denominator, where `stitch` sums two 1-D window folds while the
  hand-rolled twin folds a replicated 2-D kernel. `stitch(weight="uniform")`
  is still bit-identical to `reconstruct`. Nothing about the round-trip
  contract changed; the documentation was simply asserting more than the code
  delivered.
- Documentation corrections found by auditing every page against the code:
  the changelog's reference links did not define the two most recent versions;
  `docs/AUXILIARY.md` listed wheel contents that predate three releases;
  `docs/SCOPE.md` still promised "pure-Python single-threaded", which the
  rayon-parallel kernel contradicts; `docs/ROADMAP.md` still named hatchling;
  GUIDE said the library "is not faster", that the no-zstandard branch is
  untested, and that CI is six cells; the cover pages pointed at `USAGE.md` as
  a walkthrough of 20 symbols when it covers 18 and says so. `CONTRIBUTING.md`
  told a contributor to run `pytest` after a `uv sync` that does not install it.

### Notes

- No signature, no name and no output value changed. The public surface is the
  same 20 names, still pinned by `tests/test_public_api.py`.
- Measured on torch 2.14, CPU, mean over the dev machine: `reconstruct` at
  3x512x512 p=32 s=16 goes 11.4 ms to 2.5 ms (4.5x), at 3x2048x2048 p=64 s=32
  477.9 ms to 31.8 ms (15.0x); `stitch[hann]` 21.6 ms to 7.0 ms (3.1x) and
  488.7 ms to 38.8 ms (12.6x). The gain is algorithmic rather than a thread
  count: the pure `F.fold` measured between 365 and 465 ms on that largest
  case at 4, 8, 16 and 36 torch threads.

## [0.5.0] - 2026-09-02

### Added

- Python 3.14 is supported and declared. The classifiers list it, the CI
  matrix runs the full suite plus `ruff check` and `mypy --strict` against it
  on Ubuntu and Windows, and all six cells are green. The floor stays at 3.12
  because `cache.py` uses PEP 695 generic syntax, which 3.11 cannot parse.

### Changed

- `tilings`/`paired_tilings` no longer emit degenerate single-patch overlap
  specs: with one patch the stride is unobservable and the spec duplicated
  the exact tile. `tilings((28, 28), allow_overlap=True)` now returns 73
  specs instead of 100; `paired_tilings((14, 14), (28, 28), allow_overlap=True)`
  returns 27 instead of 40.
- The development lock moved to torch 2.14.0 and torchvision 0.29.0, with the
  linters and the rest of the toolchain along with it. The full
  126,736-geometry exactness sweep passes on torch 2.14, so the count-map
  contract is unchanged by the upgrade. Runtime requirements are untouched and
  stay at `torch>=2.6`.

### Fixed

- **Public retraction: the documented exactness boundary was wrong.** The old
  wording (`k_max <= 4`, "`stride == patch_size / 2`", "within ~1 ULP" outside
  the rule) was measured false: the error grows with the pixel's coverage
  count (up to 19 ULP at count 81 in float32). The correct contract
  (ADR 0003): the `extract`/`reconstruct` round trip is bit-exact iff every
  value of the overlap count map is a power of two, which is always true
  at `stride == patch_size`, and outside the rule the per-pixel error is
  bounded by `(k+1)·eps·|v|`, with `k` the pixel's coverage count.
  Docstrings and docs (SCOPE, THEORY, GUIDE, USAGE, READMEs) now state this
  form; THEORY §9.1 records the extract-truncates / reconstruct-rejects
  asymmetry.
- Packaging: the sdist no longer carries `.superpowers/`, an untracked
  directory of agent tooling that hatchling swept in (62 files). The same
  class of leak as the `lab/` files that reached PyPI in 0.2.0.
- Documentation: GUIDE section 6 still printed the pre-0.5.0 enumeration
  output and described the single-patch duplicates as an open wart; section 7
  asserted `__version__ == "0.4.0"`; section 8 and the BibTeX entry quoted
  0.4.0 and its test counts. All four now match the release.
- Prose: the em-dashes that entered the docstrings, docs and tests during
  0.3.0 to 0.5.0 are rewritten as ordinary sentences, per the project's
  writing rule.
- Test suite: round-trip assertions now run on seeded full-mantissa noise
  (integer ramps and widened-float32 data could mask ULP-level errors); a
  falsification suite (`tests/test_exactness.py`) enumerates the 126,736
  legal geometries, samples 256 (seeded; full sweep via
  `PATCHCRAFT_SWEEP_FULL=1`), and pins both halves of the predicate; a naive
  loop-based reference (`tests/test_reference.py`) cross-checks the fast
  paths; the 20-name public surface is frozen by `tests/test_public_api.py`;
  the no-`zstandard` cache branch is now covered.

### Notes

- No signature changed. The public surface is exactly the 20 names of 0.4.0,
  now pinned by test.

## [0.4.0] - 2026-09-01

> Source milestone, never uploaded to PyPI. Its contents reached
> users inside 0.5.0. See the versioning policy in
> [`CONTRIBUTING.md`](CONTRIBUTING.md) for why the number was minted
> early and why that no longer happens.


### Added

- Optional native accelerator `patchcraft-accel` (`pip install patchcraft[accel]`):
  a Rust/pyo3 kernel for the overlap fold of `reconstruct`/`stitch`. Prebuilt
  abi3 wheels (Python 3.12+) for Windows x64, Linux x86_64 (manylinux), macOS
  arm64 and macOS x86_64; self-contained, no system dependencies, no torch
  linkage. When it is absent, ABI-mismatched, ineligible (CUDA/integer
  tensors), or disabled via `PATCHCRAFT_ACCEL=0`, every path falls back
  silently to pure torch.
- `patchcraft.accel_available()` reports whether the accelerator is active.

### Performance

- Overlap fold with the accelerator, mean of `lab/bench_phase2.py` on the
  dev machine: reconstruct 3x512x512 p=32 s=16 17.727 ms -> 2.609 ms (6.80x);
  stitch[hann] same geometry 23.714 ms -> 8.894 ms (2.67x); 3x2048x2048 p=64
  s=32 reconstruct 469.814 ms -> 32.458 ms (14.47x). The accelerated `stitch`
  also skips the full pre-multiply pass over the patches tensor.

### Notes

- Numeric equivalence accel vs pure: bit-exact (`torch.equal`) across the
  test grid (overlap x rectangular x stride∤patch x C in {1,3,4} x f32/f64).
- Linux validation: wheel
  `patchcraft_accel-0.1.0-cp312-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`
  installed and the test suite passed accelerated on Ubuntu 26.04 (WSL),
  built via the manylinux maturin container.

## [0.3.0] - 2026-09-01

> Source milestone, never uploaded to PyPI. Its contents reached
> users inside 0.5.0. See the versioning policy in
> [`CONTRIBUTING.md`](CONTRIBUTING.md) for why the number was minted
> early and why that no longer happens.


### Performance

- `extract` uses a strided-window view (`Tensor.unfold`) for `dilation == 1`,
  one copy instead of im2col + permute-contiguous: 13-21x faster on CPU,
  bit-exact. `dilation > 1` still uses `F.unfold`.
- `reconstruct` skips `F.fold` entirely on non-overlapping grids (a pure
  rearrangement, 27x faster on CPU) and computes the overlap count map in
  closed form O(H+W) instead of folding a tensor of ones.
- `stitch` builds its denominator from two 1-D window folds (the kernels are
  separable) instead of a second 2-D `F.fold`. `uniform` stays bit-exact vs
  `reconstruct`; `hann`/`gaussian` may differ by ULPs (summation order).
- `patch_metrics`/`per_patch_mse` materialize one f64 tensor instead of
  three and sync the device once instead of three times.

### Fixed

- `resize` with `backend="pil"` clamped integer tensors to the uint8 range
  before casting; values outside [0, 255] used to wrap (300 became 44).
- Removed the machine-local `cache_dir = "Z:\caches\pytest"` from
  `pyproject.toml` (created a literal `Z:\caches\...` directory on
  Linux/macOS).

### Documentation

- Corrected stale 0.2.1 version strings on all cover pages and in GUIDE.
- Corrected the gaussian-kernel floor claim in `stitch` (exp(-4) at corners,
  not exp(-2) everywhere).
- Corrected the bit-exactness rule in THEORY/USAGE (power-of-two count map).
- SCOPE §4.4 no longer claims `reconstruct` lacks a dtype guard.
- CHANGELOG: link targets for [Unreleased], [0.2.2], [0.2.1].

### Internal

- `reconstruct`/`stitch` share one fold-geometry validator
  (`patchcraft._foldgeom.check_fold_geometry`); error messages unchanged.

## [0.2.2] - 2026-08-30

Documentation release. No behaviour changes, so every call that worked on 0.2.1
works identically here, and the only file under `src/` that changed is a
docstring.

### Fixed

- **`reconstruct`'s docstring claimed the overlap round trip returns the
  original image.** It said each pixel comes back as "the average of all patches
  covering it, the same as the original when patches came from `extract`
  unmodified". The second half is false. Measured on a 16x16 image with
  `patch_size=4, stride=1`, unmodified patches straight from `extract` come back
  with `torch.equal` False and a maximum absolute error of 2.4e-07 in float32.

  The docstring now states the real rule: the round trip is bit-exact when every
  value in the count map is a power of two, because dividing a float by a power
  of two is the one division that never rounds. It also says that widening the
  dtype does not rescue it, since the deciding axis is the geometry rather than
  the precision.
- **`pair()`'s docstring double-applied the stride, and could silently
  misplace every patch for a caller who trusted it.** It said patch `k` has
  its top-left at LR pixel `(row * sh_lr, col * sw_lr)`, but `PatchMeta.row`
  and `PatchMeta.col` already have the stride applied: they are built as
  `(k // num_w_lr) * sh_lr` and `(k % num_w_lr) * sw_lr`. Following the
  docstring multiplied by the stride a second time and landed on a different
  patch. Only the text was wrong; the code, the tests and the runtime
  behaviour were correct throughout, so no output of any released version
  changes.

  The failure mode was quiet, which is why it is worth a changelog entry: no
  exception is raised, the patch exists, and only its recorded position is
  wrong, so a consumer using patch position as a feature gets a worse model
  rather than a crash. It is also invisible at `stride == 1`, where the grid
  index and the pixel coordinate coincide, which is why it survived review.

  Root cause was a name collision rather than a typo. `row`/`col` mean grid
  indices in `THEORY.md` §1 (where `(row · sh, col · sw)` is the correct
  pixel formula) and pixel coordinates in `PatchMeta`. The `pair()` docstring
  took §1's formula and applied it to `PatchMeta`'s fields. `THEORY.md` §3
  now flags the collision explicitly instead of carrying both meanings eight
  lines apart, and `tests/test_pair.py` gains
  `test_meta_coords_are_pixels_not_grid_indices`, which uses `stride != 1`
  and asserts both that the stored coordinate indexes the right region and
  that the discarded formula indexes a different one.

  Reported from an API review done for the QSR prototype, which uses patch
  position as a context feature.

### Changed

- **The README is now a call page and the manual moved to `docs/GUIDE.md`.** The
  README had reached 864 lines, which made it a manual printed on the front
  door. It is 156 lines now, and it answers what the library is, where you are
  getting into, and which of `reconstruct` or `stitch` you want. Nothing was
  discarded: every measurement, table and long example moved into the guide,
  which gained its own table of contents.
- **PyPI gets its own page.** `pyproject.toml` publishes `README.pypi.md`, which
  stands alone for a reader arriving from a search, and carries only absolute
  links because PyPI drops relative ones.
- **A Portuguese cover page joins the English one.** `README.pt-BR.md` is the
  translation, `README.md` stays canonical, both carry an l10n colophon sharing
  one `doc_id`, and git measures whether the translation is current.

## [0.2.1] 2026-08-04

Bugfix release. Closes the full correctness backlog found by the 0.2.0 audit
(2026-08-03). Every fix below was first reproduced as a failing regression
test measuring the same quantities quoted from the audit, then fixed, then
verified by round-trip lab scripts under `lab/2026-08-04-*.py` (reports in
`Z:\outputs\patchcraft\2026-08-04-*\`). Test suite: 309 → 345 passed. No new
features; the only namespace change is `WeightKind` becoming reachable, which
was itself an audit defect.

### Fixed: the four audit defects

- **`reconstruct` and `stitch` silently zeroed every pixel the patch grid did
  not cover.** Both validated only the patch *count*
  (`n_patches == num_h * num_w`) and never the *coverage*
  (`(num_h - 1) * sh + ph == h`). A truncated grid returned a partly-black
  image instead of raising, contradicting the bit-exact round-trip guarantee
  in `docs/THEORY.md` §9.2. Measured on 0.2.0: `10×10` with `patch_size=4,
  stride=4` returned 36 of 100 pixels zeroed; `13×13` with `patch_size=5,
  stride=5` returned 69 of 169. Both functions now reject any grid whose last
  patch does not end exactly on the image edge, with a `ValueError` naming the
  covered vs. requested extents and pointing at `patchcraft.tilings`.
- **`stitch(..., weight="hann")` zeroed most of the image, not the four
  corners.** The old `_hann_1d(n)` was the symmetric window
  `0.5·(1 − cos(2πi/(n−1)))`, exactly zero at both endpoints. Measured on
  0.2.0: `12×12, patch 4, stride 4` came back with 108 of 144 pixels zeroed;
  `patch_size=2` degenerated to an all-zero window and returned an all-black
  image with no error. The window is now the interior of a longer symmetric
  Hann window, `hann_window(n + 2, periodic=False)[1:-1]`, strictly positive
  on every sample (THEORY §2.5). Output values of `stitch(hann)` change for
  every geometry; round-trip of unmodified patches remains exact.
- **`resize` corrupted integer dtypes on the torch backend.** `_resize_torch`
  cast back with a bare `out[0].to(original_dtype)`, with no clamp and no
  round. Bicubic legitimately overshoots the input range, so the cast wrapped:
  `-9.0 → 247`, `281.9 → 25`. Measured on 0.2.0: an 8×8 uint8 hard edge
  resized to 32×32 had 256 of 1024 pixels wrong, black pixels becoming 254
  and white pixels becoming 1. The cast back now rounds and clamps to the
  `torch.iinfo` range of the integer dtype. Separately, the `pil` backend's
  clamp of out-of-range floats to `[0, 1]` (the uint8 hop) is now documented
  behavior in the docstring and THEORY §9.4 instead of a silent surprise.
- **`per_patch_mse` / `per_patch_psnr` did not promote to `float64`** the way
  `patch_metrics` does. On 0.2.0, `uint8` input raised a raw torch
  `RuntimeError` with no mention of PatchCraft, and `float16` input silently
  returned `inf`. Both now compute in `float64` for any input dtype and always
  return `float64` (contract change recorded in THEORY §9.8).

### Fixed: secondary defects recorded by the audit

- **`reconstruct` and `stitch` overflowed to `inf` on `float16`/`bfloat16`.**
  `F.fold` accumulates the sum of all overlapping patches before the count-map
  division, and the numerator exceeds the fp16 finite max (65504) well before
  the division happens. Measured on 0.2.0: fp16 constant image of `10000.0`,
  `patch 3, stride 1`, returned `inf` in 144 of 256 pixels. Half-precision
  inputs now accumulate internally in `float32` (fold, count map, division)
  and are cast back to the original dtype on return.
- **`reconstruct` rejected integer dtypes with a raw torch
  `NotImplementedError`** (`col2im_out_cpu` not implemented for
  `Byte`/`Int`/`Long`). It now raises a clear `ValueError` up front, matching
  the `stitch` guard.
- **`WeightKind` was unreachable from the public namespace** despite appearing
  in `stitch`'s signature. It is now exported by `patchcraft.stitch` and
  re-exported by `patchcraft` (public API: 18 → 19 symbols).

### Fixed: CI and packaging (carried over from the audit pass)

- The sdist no longer ships `lab/` or `.vscode/`. The published
  `patchcraft-0.2.0.tar.gz` contains `lab/usage_demo.py`,
  `lab/usage_demo.out` and `lab/2026-05-16-roundtrip-mnist.py`, three files
  that `lab/.gitignore` excludes from version control, which made that sdist
  impossible to reproduce from any commit. The wheel was never affected.
- `.github/workflows/release.yml` passes `skip-existing: true` to
  `gh-action-pypi-publish`, so re-running the pipeline on an already-published
  version is a no-op instead of a hard failure that also skips the
  GitHub Release job. The `validate` job now refuses to proceed when the tag
  does not match `patchcraft.__version__`.
- Both workflows run `uv sync --locked`, so `uv.lock` is now actually enforced
  in CI rather than being advisory.

## [0.2.0] 2026-05-17

Second public release. Adds three feature groups motivated by the QPatchSR
super-resolution consumer plus internal ergonomics. No breaking changes vs
v0.1.0, so all v0.1.0 imports keep working.

### Changed: package name (twice, both on 2026-05-17)

The project shipped v0.1.0 to GitHub under the name **PatchKit** and was
renamed twice in the run-up to the first PyPI upload, each time because the
name was already taken:

1. `patchkit` → `patchforge` (commit `f761834`), because `pypi.org/project/patchkit/`
   belongs to an unrelated model-patching utility.
2. `patchforge` → `patchcraft` (commit `627a9c8`, final), because
   `pypi.org/project/patchforge/` was also taken, by a llama-server CLI.

Both renames were done by string substitution across the tree, which rewrote
the historical entries below: the v0.1.0 section of this file says
`patchcraft`, but `git show v0.1.0:pyproject.toml` says `name = "patchkit"`
and `git ls-tree v0.1.0 src/` says `src/patchkit`. **v0.1.0 was never
published to PyPI under any name**: `patchcraft` 0.2.0 is the first and only
PyPI release, so no import path that ever existed on PyPI has changed, and no
migration shim is needed. Read the v0.1.0 section as a record of *what the API
was*, not of *what the package was called*.

### Added: cross-resolution geometry (THEORY §1.5, §9.7)

Motivated by the QPatchSR consumer's question: "given two image shapes
(LR and HR of the same source), what `(patch_size, stride)` on each
side yields the same number of patches with corresponding regions?"
Three new helpers in `patchcraft.geometry`:

- **`scale_factor(lr_shape, hr_shape) -> int | None`** returns the
  integer `k` such that `hr.shape[-2:] == (k * lr.shape[-2], k *
  lr.shape[-1])`, or `None`. Accepts `(H, W)` or `(C, H, W)`. Pre-
  flight check for `pair`.
- **`paired_tilings(lr_shape, hr_shape, *, allow_overlap=False, ...)`**
  enumerates every `(lr_spec, hr_spec)` pair where both fully cover
  their respective image and produce identical patch counts. Patch
  `k` on each side covers the same image region.
  Example: `paired_tilings((14, 14), (28, 28))` returns three pairs:
  `(p_lr=2, p_hr=4, total=49)`, `(p_lr=7, p_hr=14, total=4)`,
  `(p_lr=14, p_hr=28, total=1)`.
- **`PairedTilingSpec(lr, hr, scale_factor)`** is a `NamedTuple` carrying
  both sides and the discovered scale factor.

### Added: patch-level pixel metrics (THEORY §1.6, §9.8)

Canonical reductions so consumers don't reinvent slightly-divergent
versions in every project. New module `patchcraft.metrics`:

- **`patch_metrics(a, b, *, max_value=1.0) -> dict[str, float]`**:
  scalar `mae`, `mse`, `max_abs`, `psnr_db` over the full tensor
  (any matching shape works). Internal accumulation in `float64`
  for stability; PSNR returns `+inf` for identical inputs.
- **`per_patch_mse(a, b) -> Tensor[L]`** gives one MSE per patch in a
  `(L, C, h, w)` stack.
- **`per_patch_psnr(a, b, *, max_value=1.0) -> Tensor[L]`** gives one
  PSNR per patch. Identical patches yield `+inf` via `torch.where`
  (no clamp tricks).

Explicitly **not** included: SSIM, MS-SSIM, LPIPS, FID, any windowed
or learned metric. Use `pytorch-msssim`, `lpips`, `clean-fid` on the
caller side ([SCOPE.md](docs/SCOPE.md) §4.3 explains the boundary).

### Added: patch stitching for modified patches (THEORY §2.5, §9.9)

`reconstruct` is the bit-exact inverse of `extract`. When patches have
been modified (model output, denoised, super-resolved), averaging them
back uniformly shows visible seams at patch boundaries. `stitch` is the
seam-aware counterpart: it folds patches weighted by a 2-D window
kernel so each pixel "trusts" patches closer to its center more.

- **`stitch(patches, image_shape, stride, *, weight="uniform"|"hann"|"gaussian", dilation=1)`**
  keeps the same `F.fold` geometry and rejections as `reconstruct`; adds a
  weighted-blend numerator over a weighted-sum denominator. With
  `weight="uniform"` it is mathematically equivalent to `reconstruct`
  (covered by a bit-exact equality test on no-overlap and `allclose`
  on overlap). With `"hann"` it strongly suppresses seams at the
  cost of zeroing image corners that fall on Hann's edge-weight-zero
  region (documented artifact). With `"gaussian"`
  (per-axis `sigma = max(1.0, n / 4.0)`) it blends smoothly with no
  corner artifact.

Floating-point patches only, because window kernels are float-valued and we
refuse to silently quantize or implicitly promote. Caller converts to
`float` first.

### Changed

- Public API surface: 11 → 18 symbols.
- [`docs/SCOPE.md`](docs/SCOPE.md) gains rows for paired tilings,
  pixel metrics, and stitch; §4.3 discusses why pixel metrics stayed
  core while windowed/learned metrics did not, §4.4 explains why
  `stitch` is a separate function from `reconstruct` rather than a
  kwarg.
- [`docs/THEORY.md`](docs/THEORY.md) gains §1.5 expansion (cross-
  resolution paragraphs), §1.6 (patch comparison metrics), §2.5
  (stitch: math, kernels, why it is separate), §9.7
  (paired tilings contract), §9.8 (metrics contract), §9.9 (stitch
  contract).

## [0.1.0] 2026-05-16

First public release. Public API stable; signatures will only change in 1.x.

### Added: core (one image at a time)

- **`extract(image, patch_size, stride, dilation=1)`** gives patches from a
  `(C, H, W)` tensor via `torch.nn.functional.unfold`. Truncation-only
  boundary; returns `Tensor[0, C, ph, pw]` when geometry fits no patch.
  Per [ADR 0001](docs/ADR/0001-patch-extraction-api.md).
- **`Patchify(patch_size, stride, dilation=1)`** is the callable wrapper for
  `torchvision.transforms.Compose([...])`. Eager geometry validation in
  `__init__`; `__slots__`-bound (no state beyond config). Per
  [ADR 0002](docs/ADR/0002-patchify-transform.md).
- **`reconstruct(patches, image_shape, stride, dilation=1)`** is the inverse
  of `extract` via `F.fold` plus a fold-of-ones count map. Bit-exact
  round-trip for `stride == patch_size`; weighted-exact for overlap.
  Rejects `dilation != 1` and `stride > patch_size` (partial coverage
  is forbidden by design, because synthesizing pixel values is not PatchCraft's
  job).
- **`pair(lr_image, hr_image, lr_patch_size, scale_factor, stride, *, image_id=None)`**
  gives LR/HR patch correspondences. Returns a frozen `PatchPair`
  dataclass with `lr_patches`, `hr_patches`, `metas`. Integer
  `scale_factor` only. LR and HR must share `C`, dtype, and device.
- **`PatchPair`**, **`PatchMeta`** are frozen `@dataclass(slots=True)`.
  `PatchMeta` carries `patch_index`, `row`, `col` (LR coords),
  `lr_patch_size`, `hr_patch_size`, `image_id`. CPU-only metadata.
- **`resize(image, target_size, backend="pil", resample=None)`**:
  single-image resize. Output type matches input
  (PIL → PIL, Tensor → Tensor). Cross-backend conversions go through
  a float32 [0, 1] / uint8 hop (numpy intermediate; no torchvision in
  the core). CUDA tensors accepted only with `backend="torch"`.
- **`Cache(root, namespace, version=1)`** is a content-addressed disk
  cache. `key_for(*parts) → str`, `put(key, bytes)`, `get(key) → bytes | None`.
  Atomic write via `*.tmp` + `os.replace` with retry on transient
  `PermissionError` (5 attempts on put with exponential backoff
  `0.25/0.5/1/2/4` s, which handles OneDrive, antivirus, Windows Search
  races). Optional zstandard compression at level 3 (`[cache]` extra);
  uncompressed fallback when not installed. Sidecar JSON carries
  SHA-256 checksum; corruption surfaces as `OSError`.
- **`num_patches(image_shape, patch_size, stride, dilation=1)`** is the
  patch count formula, exposed as a function. No allocation, no
  tensor. Accepts `(H, W)` or `(C, H, W)`.
- **`tilings(image_shape, *, allow_overlap=False, min_patch_size=2, max_patch_size=None)`**
  enumerates every square, full-coverage `(patch_size, stride)`
  geometry. Always emits `dilation=(1, 1)`. With default flags returns
  exact tilings only (`patch_size == stride`, divisibility); with
  `allow_overlap=True` adds clean-edge overlap geometries. Truncated
  geometries are deliberately excluded, because the function answers "what is
  sound by construction?", not "what will `extract` accept?".
- **`TilingSpec`** is a `NamedTuple(patch_size, stride, dilation,
  num_patches, total_patches, overlap)`.

### Added: packaging

- `py.typed` marker (PEP 561): downstream `mypy` now honors PatchCraft's
  type hints.
- `[cache]` extra: pulls `zstandard>=0.22` for compressed cache
  entries. Core works without it.

### Out of scope (v0.1.x)

- Multi-image batched API: use a `for` loop, `torch.vmap`, or a
  `DataLoader`. See `Patchify` for `transforms.Compose` integration.
- Dataset orchestration (download, batching, sampling): the auxiliary
  framework in [`tests/_datasets.py`](tests/_datasets.py) handles this
  for the test suite and `lab/` scripts; it is not shipped in the wheel.
- Channels-last layout, quantization, `nn.Module` integration:
  documented in [`docs/THEORY.md`](docs/THEORY.md) §6 and §8 (open
  questions).

### Documentation

- [`docs/THEORY.md`](docs/THEORY.md) has §0 binding scope, §§1–6 design
  decisions per primitive, §7 resolved questions, §8 open questions,
  §9 the per-API condition contract (Accepts / Rejects / Out of scope)
  that the test suite mirrors.
- [`docs/ADR/0001-patch-extraction-api.md`](docs/ADR/0001-patch-extraction-api.md)
  and [`docs/ADR/0002-patchify-transform.md`](docs/ADR/0002-patchify-transform.md).
- [`README.md`](README.md) covers installation, the car-vs-track metaphor,
  validation lab.

[Unreleased]: https://github.com/LeoPR/PatchCraft/compare/v0.6.1...HEAD
[0.6.1]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.6.1
[0.6.0]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.6.0
[0.5.7]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.5.7
[0.5.6]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.5.6
[0.5.5]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.5.5
[0.5.4]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.5.4
[0.5.3]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.5.3
[0.5.2]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.5.2
[0.5.1]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.5.1
[0.5.0]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.5.0

<!-- 0.4.0 and 0.3.0 are deliberately unlinked: they are source milestones that
     were never tagged and never released, as their own entries say. -->
[0.2.2]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.2.2
[0.2.1]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.2.1
[0.2.0]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.2.0
[0.1.0]: https://github.com/LeoPR/PatchCraft/releases/tag/v0.1.0
