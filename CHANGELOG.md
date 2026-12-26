[ภาษาไทย](CHANGELOG.th.md)

# Changelog

Each stage started with a problem we measured. These are the main steps, what we changed and what happened.

> Do not compare speeds between stages. The model, Mac and settings changed along the way. Each result compares like with like only inside its own stage.

Version numbers count engine builds. Some were experiments that were never put into use, so the list has gaps.

## v51: Faster reading and answers that survive a crash

25 December 2026 · Mac mini M2 Pro, 16 GB RAM

- **Problem:** Long documents were slow to read, and a crash lost the answer.
- **Change:** The graphics processor now helps read prompts. Every token is saved, so an unfinished answer continues after a restart.
- **Result:** A 5,693-token document took 80 seconds instead of 131. The 51-question score stayed at 47. One answer ran to 32,176 tokens without stopping. A real power cut has not been tested.

## v50: Stops cutting answers short

25 December 2026 · Mac mini M2 Pro, 16 GB RAM

- **Problem:** The safety guard stopped answers when swap grew, even if the Mac had plenty of room left.
- **Change:** Swap growth now shrinks the cache first. The engine pauses under critical pressure and then carries on.
- **Result:** With 2.5 GB of simulated swap growth, the earlier test build stopped after 3 tokens. v50 wrote all 1,200.

## v41 - v45: Clean Thai answers

5 to 10 December 2026 · Mac mini M2 Pro, 16 GB RAM

- **Problem:** The original Qwen4 mixed Chinese into 6 of 16 Thai answers.
- **Change:** Added a filter for allowed scripts and a rule against joining scripts inside a word. The filter opens up when a question is about another language.
- **Result:** Chinese fell to 0 of 16 answers, although some junk Latin words remained. v45 also runs more Qwen4 variants.

## v36 - v40: Keeps answering when other apps need memory

4 to 5 December 2026 · Mac mini M2 Pro, 16 GB RAM

- **Problem:** When a test app took 6 GB, v38 stopped the Qwen4 answer after about 1,800 tokens.
- **Change:** The engine frees memory faster and takes it back sooner. It also reads prompts in blocks of 1,024 tokens.
- **Result:** In the same test, v40 finished 2,500 tokens at 16.6 tokens per second. Reading a 2,000-token prompt went from 36 to 45 tokens per second.

## v33 - v35: A 36 GB model on a 16 GB Mac

4 December 2026 · Mac mini M2 Pro, 16 GB RAM

- **Problem:** Qwen4 35B is more than twice the size of the Mac's memory and uses new layer types.
- **Change:** Built support for it and checked the first 12 tokens against llama.cpp. Then we tuned the cache, SSD reads and core use.
- **Result:** Speed rose from 13.9 to 23.5 tokens per second. The tuned settings skip the lowest-ranked experts when they are not in memory.

## v28 - v32: Read from two SSDs at once

28 to 29 November 2026 · Mac mini M2 Pro, 16 GB RAM

- **Problem:** Inkling 2 Mini, a new kind of model, spent 37 percent of its time waiting for the SSD.
- **Change:** Added support for the model, then split each expert read between two drives.
- **Result:** With every expert in use, speed rose from 5.3 to 8.0 tokens per second. The first-word probabilities matched llama.cpp closely.

## v21 - v24: Moved to a 16 GB Mac and tuned for it

11 to 12 November 2026 · Mac mini M2 Pro, 16 GB RAM

- **Problem:** The new Mac has twice the memory speed, but attention took as long as before.
- **Change:** Permanent worker threads replaced the system scheduler, and routing now runs in parallel.
- **Result:** v21 averaged 21.0 and v24 averaged 26.7 tokens per second in the same test. On a quiet machine, v24 reached about 30.

## v19 - v20: Less waiting between processor cores

8 November 2026 · Mac mini M2, 8 GB RAM

- **Problem:** Each word needed about 160 small jobs in the attention layers alone, and starting them cost time.
- **Change:** Related jobs were merged, and more of the work was shared between cores.
- **Result:** v19 averaged 12.5 and v20 averaged 13.0 tokens per second over three quiet runs. v20 wrote the same tokens as v19 in the exact-output check.

## v18: Memory use that shrinks and grows

7 November 2026 · Mac mini M2, 8 GB RAM

- **Problem:** Opening another app during an answer pushed the Mac into swap.
- **Change:** The expert cache now gives memory back when other apps need it, and grows again later.
- **Result:** With a test app taking 500 MB, the answer finished at 8.6 tokens per second. Swap grew by about 200 MB, against 500 MB in our first attempt.

## v10: Support for smaller Q3 files

2 November 2026 · Mac mini M2, 8 GB RAM

- **Problem:** The 21.7 GB Q4 file spent most of its time waiting for the SSD.
- **Change:** Added the maths needed for Q3_K files, so the same model takes 17.7 GB.
- **Result:** Speed rose from 4.2 to 6.1 tokens per second with the same cache size. One of ten answers became partly wrong.

## v6 - v7: Read a long document once

1 November 2026 · Mac mini M2, 8 GB RAM

- **Problem:** Reading an 8,078-token document took 6.5 minutes, every time.
- **Change:** The reading state is saved to the SSD. The chat page also starts reading while you type.
- **Result:** The saved state loads in 0.07 seconds and gives the same answer. In a 1,081-token test, the wait for the first word fell from 50.2 to 3.5 seconds.

## v1 - v5: A first engine that reads experts from the SSD

31 October to 1 November 2026 · Mac mini M2, 8 GB RAM

- **Problem:** A 22 GB Qwen3.6 35B file did not fit in 8 GB. With the llama.cpp settings we tried, it wrote 0.058 tokens per second and swap peaked at 35.5 GB.
- **Change:** We wrote our own engine in C. It keeps the core layers mapped from the file and loads only the experts each word needs.
- **Result:** The same model reached 4.6 tokens per second. It also found a hidden fact in a 16,110-token document.

## What we tried and dropped

- **Guessing several words ahead:** Checking three words at once cost 4.8 times as much as one, so guessing would have made it slower.
- **Locking the cache in memory:** It was faster at first, but swap grew from 2.2 to 6.2 GB when more apps opened. We turned it off by default.
- **Sharing every layer with the graphics processor:** Writing slowed from 24.4 to about 20 tokens per second, so only the last step is shared.
