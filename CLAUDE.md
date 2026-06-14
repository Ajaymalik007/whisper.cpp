# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

whisper.cpp uses CMake as its primary build system.

```bash
# Standard build (Release mode is the default)
cmake -B build
cmake --build build -j --config Release

# Build with GPU backend (examples: CUDA, Metal/Apple, Vulkan)
cmake -B build -DGGML_CUDA=ON
cmake -B build -DGGML_METAL=ON
cmake -B build -DGGML_VULKAN=ON

# Build with optional features
cmake -B build -DWHISPER_SDL2=ON        # enable microphone input examples
cmake -B build -DWHISPER_FFMPEG=ON      # enable non-WAV audio formats (Linux only)
cmake -B build -DWHISPER_COREML=ON      # enable Apple Neural Engine
cmake -B build -DWHISPER_OPENVINO=ON    # enable Intel OpenVINO

# Build as a dependency from another CMake project (disables tests/examples by default)
add_subdirectory(whisper.cpp)
```

Binaries land in `build/bin/`, libraries in `build/lib/`.

The Makefile is a convenience wrapper: `make build` runs the CMake steps above, and targets like `make base.en` download the corresponding model and run it on samples in `./samples/`.

## Models

Models must be downloaded separately before running any example or test:

```bash
# Download a specific model (stored in models/)
bash ./models/download-ggml-model.sh base.en

# Available sizes: tiny, tiny.en, base, base.en, small, small.en,
#                  medium, medium.en, large-v1, large-v2, large-v3, large-v3-turbo
```

Test models (prefixed `for-tests-`) are smaller quantized variants stored in `models/` and used exclusively by the test suite.

## Tests

```bash
# Build with tests enabled (ON by default when building standalone)
cmake -B build -DWHISPER_BUILD_TESTS=ON
cmake --build build -j

# Run all tests
ctest --test-dir build

# Run a single test by name
ctest --test-dir build -R test-whisper-cli-tiny

# Run tests by label (tiny, base, small, medium, large, en, unit, gh)
ctest --test-dir build -L tiny
ctest --test-dir build -L unit

# Verbose output
ctest --test-dir build --output-on-failure
```

Tests require pre-downloaded `for-tests-*` model files in `models/` and `samples/jfk.wav`.

**Test types:**
- `test-whisper-cli-*` — integration tests running the CLI binary against a model + audio file
- `test-vad` — unit test for Voice Activity Detection in isolation
- `test-vad-full` — VAD integrated with `whisper_full`; requires `models/ggml-base.en.bin`
- `test-c.c` — compile-only check for the C API

Test source lives in `tests/`. C++ test files require C++17 (`set(CMAKE_CXX_STANDARD 17)`).

## Architecture

### Library vs. examples split

The project exposes a pure **C API** (`include/whisper.h`) backed by a single implementation file (`src/whisper.cpp`, ~330 KB). All example programs link against this library; they never reach into `src/` internals directly.

```
include/whisper.h        ← public API (the only header consumers need)
src/whisper.cpp          ← complete encoder/decoder implementation
src/whisper-arch.h       ← tensor name mappings for the Whisper model architecture
src/coreml/              ← Objective-C++ Core ML encoder (Apple only)
src/openvino/            ← OpenVINO encoder wrapper (Intel)
```

### GGML backend

The neural network tensor operations are handled entirely by **GGML**, which lives in the `ggml/` subdirectory as a vendored copy (tracking [ggml-org/ggml](https://github.com/ggml-org/ggml)). GGML provides:
- CPU kernels with AVX/NEON/VSX intrinsics
- GPU backends: CUDA (`ggml/src/ggml-cuda/`), Metal (`ggml/src/ggml-metal/`), Vulkan, SYCL, HIP
- A compute-graph IR that whisper.cpp builds and dispatches

Whisper-specific code never calls GPU APIs directly; it builds a `ggml_cgraph` and GGML dispatches it to whatever backend was compiled in. Set `WHISPER_USE_SYSTEM_GGML=ON` to link against an externally installed GGML instead of the bundled copy.

### Inference flow

1. `whisper_init_from_file_with_params()` — loads weights from a GGML binary model file into a `whisper_context`
2. `whisper_full()` — top-level entry point: takes raw PCM f32 audio at 16 kHz, runs mel-spectrogram extraction, encoder, then autoregressive decoder
3. Result extraction: `whisper_full_n_segments()` / `whisper_full_get_segment_text()` / `whisper_full_get_segment_t0()`

`whisper_context` is not thread-safe for concurrent inference; create one context per thread or use `whisper_full_parallel()`.

### Examples

`examples/` contains ~25 standalone programs. Shared utilities extracted across examples:

| File | Purpose |
|------|---------|
| `examples/common.h/cpp` | CLI argument parsing, audio I/O helpers, vocabulary utilities |
| `examples/common-ggml.h/cpp` | GGML model loading helpers |
| `examples/common-whisper.h/cpp` | Higher-level whisper helpers shared by examples |
| `examples/grammar-parser.h/cpp` | GBNF grammar parsing for constrained decoding |

Key examples: `cli/` (main transcription tool), `server/` (HTTP REST server using httplib), `bench/` (performance benchmarking), `quantize/` (model quantization), `vad-speech-segments/` (Voice Activity Detection pipeline).

### Quantization

Model files can be quantized to reduce size and increase CPU throughput:

```bash
./build/bin/quantize models/ggml-base.en.bin models/ggml-base.en-q5_0.bin q5_0
```

Supported formats include Q4_0, Q5_0, Q8_0, and F16. Quantization lives in `src/whisper.cpp` and works on the loaded weight tensors.

## Naming conventions

- **Types / structs**: `whisper_` prefix, `snake_case` (e.g., `whisper_context`, `whisper_full_params`)
- **Public functions**: `whisper_` prefix, `snake_case` (e.g., `whisper_full()`, `whisper_init_from_file()`)
- **Constants / enums**: `UPPER_CASE` with `WHISPER_` prefix (e.g., `WHISPER_SAMPLE_RATE`, `WHISPER_AHEADS_TINY`)
- **GGML symbols**: `ggml_` prefix following the same pattern
- **CMake options**: `WHISPER_*` for whisper-specific, `GGML_*` for backend options (old `WHISPER_CUDA` etc. are deprecated aliases)

## CI

GitHub Actions workflows are in `.github/workflows/`. The main pipeline (`build.yml`) triggers on pushes to `master`, version tags (`v*`), and pull requests. It tests Linux, macOS, and Windows across x86_64 and ARM64 with multiple GPU backends.

A custom cloud CI framework (`ci/run.sh`) provides extended hardware testing. It is triggered by including `ggml-ci` in a commit message. Environment variables like `GG_BUILD_CUDA`, `GG_BUILD_METAL`, and `GG_BUILD_VULKAN` control which backends are exercised.
