<p align="center"><img src="assets/logo.png" width="220" alt="SSDMOE"></p>

[ภาษาไทย (คู่มือเต็ม)](README.th.md)

# SSDMOE: run AI models larger than your Mac's memory

SSDMOE is a language-model engine for Apple Silicon, written from scratch in C. It runs Mixture-of-Experts (MoE) models of roughly 10 to 36 GB on Macs with 8 to 16 GB of memory. The model stays on the SSD, and only the parts needed for the next word are loaded into memory. Everything runs locally, and no data leaves the machine.

**Current version: v51** (25 December 2026) · [Version history](CHANGELOG.md) · [Test results](docs/TEST_RESULTS.md)

## Measured speed

Mac mini M2 Pro, 16 GB memory.

| Model (file size) | Setup | Speed |
|---|---|---|
| Qwen3.8 35B Q3_K_M (17.7 GB) | One SSD, recommended settings, other apps open (26 Dec 2026) | 12-20 tokens/s |
| Qwen3.8 35B Q3_K_M (17.7 GB) | Fully tuned, two SSDs read in parallel, idle machine (Nov 2026) | about 29 tokens/s |
| Qwen4 35B TH Q4_K_M (36 GB) | Tuned, two SSDs read in parallel, idle machine (Dec 2026) | about 23 tokens/s |

Speed depends on the SSD, free memory and what else is running, and on the length of the answer. That is why the table above and the test below differ.

Side by side with llama.cpp on the same Mac (26 Dec 2026, idle, median of 3 rounds, tokens/s):

| Setup | 36 GB model | 17.7 GB model |
|---|---|---|
| llama.cpp, the fastest setting we found | 5.7 | 14.5 |
| SSDMOE, every expert used, one SSD | 7.3 | 14.4 |
| SSDMOE, fully tuned, two SSDs | 18.4 | 23.8 |

The tuned settings skip the lowest-ranked experts when they are not in memory, which can cost some accuracy. Method, limits and all 36 runs: [test results](docs/TEST_RESULTS.md).

## What the tests show

All on one Mac mini M2 Pro with 16 GB of memory. The [test results](docs/TEST_RESULTS.md) page has the method, limits and raw answers.

- **Clean Thai:** the original Qwen4 mixed Chinese into 6 of 16 Thai answers. With our filter it was 0 of 16, although some junk Latin words remained.
- **Answer quality:** the Thai-tuned model we use, made by another developer, scored 47 of 51 on our own test. Repeat runs gave 45 to 47.
- **Tuning:** the same 36 GB model went from 13.9 to 23.5 tokens per second.
- **Reading:** v51 read a 5,693-token document in 80 seconds instead of 131.

## How it got here

| Version | Date (2026) | Main step |
|---|---|---|
| v1 - v5 | 31 Oct - 1 Nov | First engine that reads experts from the SSD, on an 8 GB Mac |
| v18 | 7 Nov | Cache that shrinks and grows with free memory |
| v21 - v24 | 11 - 12 Nov | Tuned for a 16 GB M2 Pro |
| v28 - v32 | 28 - 29 Nov | Reads from two SSDs at once |
| v33 - v35 | 4 Dec | Runs a 36 GB model on a 16 GB Mac |
| v41 - v45 | 5 - 10 Dec | Clean Thai answers |
| v50 - v51 | 25 Dec | Answers are not cut short, and survive a crash |

The [changelog](CHANGELOG.md) gives the problem, change and measured result for each step, including ideas that did not work.

## Install

Requires an Apple Silicon Mac, about 20 GB of free SSD space per model, and the Xcode Command Line Tools.

```sh
git clone https://github.com/GBsoul/SSDMOE.git && cd SSDMOE
./install.sh    # builds the engine, then offers a model that fits your memory
./start.sh      # opens the chat page at http://127.0.0.1:8767
```

To use another model, put its `.gguf` file in `models/` (Qwen4 files go in `models/qwen4/`). Supported architectures: `qwen3moe`, `qwen35moe`, `qwen4exp`, `gemma4` (MoE), `gpt-oss`, `bailingmoe2`, `kimi-linear`, `inkling2_loop`.

## How it works

- **Dense weights** (attention, norms, embeddings) are memory-mapped read-only.
- **Experts** are read from the SSD into a cache sized to the free memory, bypassing the system file cache.
- **Compute** uses hand-written NEON kernels on the CPU. On supported models, Metal reads long prompts faster.
- **Memory guard**: the engine refuses to start without enough memory, gives cache back under pressure, and stops before the Mac starts swapping heavily.
- **Crash-safe answers**: an unfinished answer is kept on disk and continues from the last word when the page restarts.

## Speed settings that change the output

For its recommended model on Macs with 16 GB or more, the installer writes a `.opts` file with `--drop-rank 6`. This skips the two lowest-ranked of the eight experts when they are not already in memory. Remove that setting to run every expert the model selects.

To read from two SSDs, create a second copy of the experts with `ssdmoe/tools/make_mirror.py`, then add `--mirror <file>` to the `.opts` file.

## Known limits

- Tested on M2 and M2 Pro only. It compiles for M1, but has not been run on one.
- The chat page is in Thai.
- MoE models only. Dense models can be run through `llama-server` from the same page.

## What comes next

- The same llama.cpp comparison on other Macs
- Installation tests on more Mac models
- An English chat page
- A small Thai model tuned to run well on SSDMOE

## License

MIT, see [LICENSE](LICENSE). `ssdmoe/iq3s_grid.h` is from ggml (MIT).
