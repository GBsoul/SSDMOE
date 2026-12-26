[ภาษาไทย](TEST_RESULTS.th.md)

# Keeping Chinese out of Thai answers

Open models often drop Chinese words into Thai sentences. We are Thai, so we built a fix and measured it on a Mac mini M2 Pro with 16 GB of RAM.

## Chinese in the middle of a Thai answer: 6 of 16, down to 0

We asked 16 everyday questions in Thai and counted foreign characters in the raw answers. The first two columns are the same model, without and with our filter.

*Tested on a Mac mini M2 Pro with 16 GB of RAM*

|  | Original model | Original model + our filter | Thai-tuned model from another developer | That model + our word-joining rule |
|---|---|---|---|---|
| Answers with Chinese mid-sentence | 6 of 16 | 0 of 16 | 0 of 16 | 0 of 16 |
| Answers with other foreign scripts | 3 of 16 | 0 of 16 | 0 of 16 | 0 of 16 |
| Latin-letter words in all answers | 71 | 93 | 43 | 19 |

Latin-letter words include normal terms such as brand names. Our filter does not remove them, and the count went up. The other developer's Thai tuning is their work, not ours. Its Chinese appeared only as notes in brackets, in 2 answers. Each column is one run on 6 December 2026, so small differences may be chance.

## The same questions, before and after

*Tested on a Mac mini M2 Pro with 16 GB of RAM*

| Question | Original model | With our filter |
|---|---|---|
| How to cook creamy tom yum | ข่า 4-5**薄片** | ข่า 4-5 ชิ้น<br>Clean: the Chinese word for slices became Thai. |
| A three-day trip to Nan | สะดวกที่สุด**因为**เส้นทางสวยมาก | สะดวกที่สุด!<br>Clean: the Chinese word for because is gone. |
| Pros and cons of working from home | สามารถจัดตาราง**工作时间**ได้เอง | สามารถจัดตารางเวลาทำงานเองได้ **sesuaiisonfits**<br>Not perfect: no Chinese, but a junk Latin word slipped in. |

## The same idea on another engine

This test did not run on SSDMOE. It used another developer's engine and a heavily compressed 2-bit model, with our Thai lock added to the output. This version of the lock is not in our GitHub repository yet.

*Tested on a Mac mini M2 Pro with 16 GB of RAM*

| 16 questions in Thai | Original | With our Thai lock |
|---|---|---|
| Answers with Chinese | 13 of 16 | 0 of 16 |
| Latin-letter words | 820 | 0 |

Zero in both runs of the final version, 17 and 18 December 2026. The first version still left Chinese in 2 answers. The lock slows writing from about 37 to 34 tokens per second in this test. It is relaxed for code and for questions about other languages.

## How the fix works

- **Allow only the right characters:** The engine scores 136,447 of the 248,320 word pieces the model knows: Thai, Latin letters, numbers, symbols and emoji.
- **Open up when asked:** If a question is about Japanese, Chinese or Korean, only the script it needs is switched on for that answer.
- **Never glue scripts together:** A Thai word cannot continue in Latin, Chinese or Korean letters halfway through.

The method is a list of allowed characters, so it should carry over to other languages by changing the list. We have only tested Thai. When we ask about other languages, stray Chinese can still slip in: it happened in 1 of 8 such questions.

## Answer quality on 51 questions

Our own test set, written in Thai: everyday tasks, reasoning and Python. It is graded automatically, and the Python code is actually run. All local models ran on SSDMOE.

*Tested on a Mac mini M2 Pro with 16 GB of RAM*

| Model | Everyday tasks | Reasoning | Python | Total |
|---|---|---|---|---|
| Thai model we use with SSDMOE | 15 / 16 | 19 / 19 | 13 / 16 | 47 / 51 |
| Other Thai model A | 16 / 16 | 19 / 19 | 11 / 16 | 46 / 51 |
| Other Thai model B | 14 / 16 | 19 / 19 | 13 / 16 | 46 / 51 |
| Other Thai model C | 13 / 16 | 19 / 19 | 12 / 16 | 44 / 51 |
| Smaller general model, 17.7 GB | 12 / 16 | 17 / 19 | 10 / 16 | 39 / 51 |

All of these models, including the one we use, were made by other developers. SSDMOE runs them. The top scores are too close to rank: repeat runs of our chosen model gave 45 to 47. A leading cloud model scored 51 on the same set.

## Side by side with llama.cpp

The same model files and the same coding request on the same Mac, 26 December 2026. Numbers are tokens per second: the median of three rounds when idle, and the average of two rounds with another app holding 4 GB of memory.

*Tested on a Mac mini M2 Pro with 16 GB of RAM*

| Setup | 36 GB model, idle | 17.7 GB model, idle | 36 GB model, 4 GB in use | 17.7 GB model, 4 GB in use |
|---|---|---|---|---|
| llama.cpp, the fastest setting we found | 5.7 | 14.5 | 3.0 | 6.8 |
| SSDMOE, every expert used, one SSD | 7.3 | 14.4 | not measured | 11.6 |
| SSDMOE, lowest-ranked experts skipped, one SSD | not measured | 18.4 | not measured | 16.2 |
| SSDMOE, every expert used, two SSDs | 16.5 | not measured | 10.9 | not measured |
| SSDMOE, fully tuned, two SSDs | 18.4 | 23.8 | 16.6 | not measured |

With every expert used and one SSD, the two engines are equal on the smaller model. The larger lead comes from reading two SSDs and from skipping the lowest-ranked experts when they are not in memory, which can cost some accuracy. The first word of the 36 GB model came after about 4 seconds when fully tuned, against 20 for llama.cpp. For the 17.7 GB model we used llama.cpp 0.8.0 on the CPU, because its default GPU setting pushed this Mac into heavy swapping. The 36 GB model needed a development build of llama.cpp, tested on the CPU only.

Download all 36 runs: [llama-compare.json](llama-compare.json)

## What our tuning added to speed

The same 36 GB model on the same Mac, writing 200 tokens on an idle machine, 4 December 2026.

*Tested on a Mac mini M2 Pro with 16 GB of RAM*

| Setting added | Tokens per second |
|---|---|
| Engine before tuning | 13.9 |
| Smarter cache, skip the lowest-ranked experts | 16.4 |
| Read from two SSDs at once | 19.2 |
| Smaller mixing layers kept in RAM | 22.2 |
| Use all 10 processor cores | 23.5 |

That is 69 percent faster in total. With the Thai filter on, a separate 10-question check stayed at 6 of 6 on its graded questions, at 22.9 tokens per second against 22.1 without it.

## Check the answers yourself

The file has all 16 questions with the raw answers behind the first table. [thai-test-16.json](thai-test-16.json)
