<p align="center"><img src="assets/logo.png" width="220" alt="SSDMOE"></p>

# SSDMOE — run MoE models bigger than RAM, streamed from SSD (Apple Silicon)

A from-scratch C engine (no llama.cpp code) that keeps the dense weights in a read-only mmap and streams
MoE experts from the SSD into a fixed-size LRU cache, with next-layer expert prefetch overlapping compute.
Includes a chat CLI, a local live web page with model picker, and an optional Telegram bot.

Measured on Mac mini M2 Pro 16 GB: Qwen3.x-35B-A3B Q3_K_M ≈ 29–30 tok/s.

## ติดตั้ง (สำหรับผู้ใช้)
ต้องมี: Mac ชิป M1/M2/M3/M4 · แรม 8 GB ขึ้นไป (แนะนำ 16 GB) · พื้นที่ว่าง ~20 GB สำหรับโมเดล

1. เปิดแอป **Terminal** แล้ววางทีละบรรทัด:
   ```sh
   git clone https://github.com/GBsoul/SSDMOE.git
   cd SSDMOE
   ./install.sh
   ```
   - ถ้าเครื่องถาม "Command Line Tools" → กด **Install** รอเสร็จ แล้วรัน `./install.sh` ใหม่
   - ตัวติดตั้งจะถามว่าโหลดโมเดลไหม (16 GB ขึ้นไป → Qwen3.8 35B ~17.7 GB, ต่ำกว่า → Ling-mini ~9.9 GB) พิมพ์ `y` แล้วรอ
2. เริ่มใช้งาน: `./start.sh` → เบราว์เซอร์จะเปิดหน้าแชท http://127.0.0.1:8765 เอง
3. ครั้งต่อไป: เปิด Terminal → `cd SSDMOE && ./start.sh` · หยุดด้วย **Ctrl+C**
4. อัปเดตเวอร์ชันใหม่: `cd SSDMOE && git pull && ./install.sh`

> repo นี้เป็น private: ต้องได้รับคำเชิญ (Collaborator) และล็อกอิน GitHub ก่อน `git clone` — ถ้าถามรหัสผ่าน ให้ใช้ `gh auth login` หรือ Personal access token แทนรหัสผ่าน

## ภาษาไทย (สรุป)
- **เอนจิน** `ssdmoe/ssdmoe.c` (v24b): ส่วน dense อยู่ใน mmap อ่านอย่างเดียว · expert อ่านด้วย `pread` + `F_NOCACHE` เข้า cache คงที่ (ขนาดตามแรม) · เดา expert ชั้นถัดไปแล้วโหลดล่วงหน้า · worker pool บน P-core · คำนวณ Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/IQ ด้วย NEON
- **กันเครื่องดับ 3 ชั้น**: ไม่เริ่มถ้าแรมไม่พอ · หยุดเองเมื่อใกล้ลิมิต · guardian process ฆ่า engine ถ้า swap โต/แรม critical (log ที่ `ssdmoe/logs/guard.log`)
- **หน้า live** `ssdmoe/viz/` — แชทในเบราว์เซอร์ http://127.0.0.1:8765 เลือกโมเดลได้, ต่อคำตอบยาวอัตโนมัติ, แสดง tok/s
- **โมเดล dense** (`models/dense/*.gguf`) รันผ่าน `llama-server` (ต้องติดตั้ง llama.cpp เอง)
- **บอท Telegram** `ssdmoe/telegram/` (stdlib ล้วน)

รุ่นที่รองรับ: `qwen3moe`, `qwen35moe` (Qwen3.6/3.8-35B-A3B), `gemma4` MoE, `gpt-oss`, `bailingmoe2`, `kimi-linear`

## Build
```sh
cd ssdmoe
clang -O3 -mcpu=native -Wall -Wno-unused-function -o ssdmoe ssdmoe.c
./ssdmoe ../models/<model>.gguf --selftest
```

## Use
Put GGUF files in `models/` (dense ones in `models/dense/`). Close heavy apps (Chrome) first.
```sh
cd ssdmoe
python3 -I chat.py ../models/<model>.gguf -- --ctx 4096          # CLI chat (/think /reset /quit)
python3 -I viz/server.py ../models/<model>.gguf -- --ctx 8192    # live page → http://127.0.0.1:8765
```
Per-model engine options can go in `models/<model>.gguf.opts` (one argument per line).

Engine options (after `--`): `--cache-mb` `--ctx` `--threads` `--spin-us` `--reserve-mb` `--max-swap-growth-mb`
`--max-footprint-mb` `--no-prefetch` `--pf-mode 0|1|2` `--pf-depth N` `--skip-w W` `--drop-rank N` `--pack FILE` `--trace FILE`

### Save / load conversation state
```sh
python3 -I chat.py ../models/<model>.gguf --doc report.txt --save-state report -- --ctx 17000
python3 -I chat.py ../models/<model>.gguf --load-state report -- --ctx 17000
```

## Tools (`ssdmoe/tools/`)
`iobench.c` SSD read speed · `simcache.py` cache simulation from a trace · `probe.py` / `topk.py` token probabilities ·
`vocab_keep.py` vocab trimming · `thermal_test.py` thermal check

## License
MIT — see `LICENSE`. `ssdmoe/iq3s_grid.h` is from ggml (MIT).
