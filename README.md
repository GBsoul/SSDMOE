<p align="center"><img src="assets/logo.png" width="220" alt="SSDMOE"></p>

# SSDMOE — รันโมเดล AI ใหญ่กว่าแรม บน Mac โดยอ่านจาก SSD

SSDMOE คือโปรแกรมรันโมเดลภาษา (LLM) แบบ MoE ขนาด 20–40 GB บน Mac ที่มีแรมแค่ 8–16 GB
โดยเก็บโมเดลไว้บน SSD แล้วดึงเฉพาะส่วนที่ใช้มาเข้าแรม — แชทได้ในเบราว์เซอร์ (หน้า live) หรือใน Terminal
ทำงานในเครื่อง 100% ไม่ส่งข้อมูลออกอินเทอร์เน็ต

ผลจริง: Mac mini M2 Pro แรม 16 GB + Qwen3.8 35B (Q3_K_M) ≈ **29 คำ(token)/วินาที**

---

## สารบัญ
1. [เครื่องที่ใช้ได้](#1-เครื่องที่ใช้ได้)
2. [ติดตั้ง (ทำครั้งเดียว)](#2-ติดตั้ง-ทำครั้งเดียว)
3. [โหลดโมเดลมาใส่โฟลเดอร์](#3-โหลดโมเดลมาใส่โฟลเดอร์)
4. [เปิดหน้า live (แชทในเบราว์เซอร์)](#4-เปิดหน้า-live-แชทในเบราว์เซอร์)
5. [วิธีใช้หน้า live](#5-วิธีใช้หน้า-live)
6. [แชทใน Terminal (ไม่ใช้เบราว์เซอร์)](#6-แชทใน-terminal-ไม่ใช้เบราว์เซอร์)
7. [อัปเดตเวอร์ชันใหม่](#7-อัปเดตเวอร์ชันใหม่)
8. [แก้ปัญหาที่พบบ่อย](#8-แก้ปัญหาที่พบบ่อย)
9. [ตัวเลือกขั้นสูง](#9-ตัวเลือกขั้นสูง)

---

## 1. เครื่องที่ใช้ได้
| รายการ | ต้องมี |
|---|---|
| เครื่อง | Mac ชิป **Apple Silicon** (M1 / M2 / M3 / M4) — Mac ชิป Intel ใช้ไม่ได้ |
| แรม | 8 GB ขึ้นไป (แนะนำ **16 GB**) |
| พื้นที่ว่าง | ~20 GB ต่อ 1 โมเดล (เก็บบน SSD ภายในหรือ SSD ภายนอกแบบเร็วก็ได้) |
| อินเทอร์เน็ต | ใช้ตอนติดตั้ง/โหลดโมเดลเท่านั้น |

---

## 2. ติดตั้ง (ทำครั้งเดียว)

### 2.1 เปิด Terminal
กด `⌘ Cmd + Space` → พิมพ์ **Terminal** → Enter

### 2.2 ล็อกอิน GitHub (เฉพาะตอน repo เป็น private)
repo นี้เป็น private — ต้อง **กดรับคำเชิญ** ในอีเมลจาก GitHub ก่อน แล้วล็อกอินในเครื่อง:
```sh
brew install gh          # ถ้ายังไม่มี Homebrew ดู https://brew.sh
gh auth login            # เลือก GitHub.com → HTTPS → Login with a web browser
```
ทำตามที่จอบอก: จดรหัส 8 ตัว → กด Enter → ใส่รหัสในเว็บ → กด Authorize → จอขึ้น `✓ Logged in as ...`
> ⚠️ ถ้า `git clone` ถาม Password **ห้ามใส่รหัสผ่าน GitHub** (ใช้ไม่ได้) ให้ทำขั้นนี้แทน

### 2.3 ดาวน์โหลดโปรแกรม
```sh
cd ~
git clone https://github.com/GBsoul/SSDMOE.git
cd SSDMOE
```
โปรแกรมจะอยู่ที่โฟลเดอร์ `~/SSDMOE` (ในโฟลเดอร์บ้านของคุณ)

### 2.4 รันตัวติดตั้ง
```sh
./install.sh
```
ตัวติดตั้งจะ:
1. เช็กว่าเป็น Mac Apple Silicon
2. เช็ก **Xcode Command Line Tools** (ตัวคอมไพล์) — ถ้ายังไม่มีจะเด้งหน้าต่างให้กด **Install** (~5–10 นาที) เสร็จแล้ว **รัน `./install.sh` ใหม่อีกครั้ง**
3. build โปรแกรม → ขึ้น `✅ build สำเร็จ`
4. ถามว่าจะโหลดโมเดลแนะนำไหม → พิมพ์ `y` แล้ว Enter (หรือ `n` ถ้าจะโหลดเองตามข้อ 3)

---

## 3. โหลดโมเดลมาใส่โฟลเดอร์

โมเดลคือไฟล์นามสกุล **`.gguf`** ต้องวางไว้ในโฟลเดอร์ **`~/SSDMOE/models/`**

```
SSDMOE/
├── models/            ← วางไฟล์ .gguf ตรงนี้
│   ├── Qwen3.8-35B-A3B-Q3_K_M.gguf
│   └── dense/         ← (ไม่บังคับ) โมเดลแบบ dense ดูข้อ 9
├── ssdmoe/            ← ตัวโปรแกรม
├── install.sh
└── start.sh
```

### 3.1 โมเดลที่แนะนำ (ทดสอบแล้ว)
| โมเดล | ขนาดไฟล์ | เหมาะกับ | ลิงก์ดาวน์โหลดตรง |
|---|---|---|---|
| **Qwen3.8 35B Q3_K_M** ⭐ | 17.7 GB | แรม 16 GB+ (ไทยดี เร็วสุด) | [โหลด](https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF/resolve/main/Qwen3.8-35B-A3B-Q3_K_M.gguf) |
| Qwen3.8 35B Q4_K_M | 21.7 GB | แรม 16 GB+ (คุณภาพสูงขึ้น ช้าลง) | [โหลด](https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF/resolve/main/Qwen3.8-35B-A3B-Q4_K_M.gguf) |
| Qwen3.6 35B UD-Q4_K_M | 22.1 GB | แรม 16 GB+ | [โหลด](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf) |
| Qwen3 30B Q4_K_M | 18.6 GB | แรม 8–16 GB | [โหลด](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf) |
| Ling-mini 2.0 Q4_K_M | 9.9 GB | แรม 8 GB (เล็ก เร็ว) | [โหลด](https://huggingface.co/inclusionAI/Ling-mini-2.0-GGUF/resolve/main/Ling-mini-2.0-Q4_K_M.gguf) |

รุ่นสถาปัตยกรรมที่รองรับ: `qwen3moe`, `qwen35moe`, `gemma4` (MoE), `gpt-oss`, `bailingmoe2`, `kimi-linear`

### 3.2 วิธีโหลด — แบบ A: ผ่านเบราว์เซอร์ (ง่ายสุด)
1. กดลิงก์ "โหลด" ในตาราง → ไฟล์ลงโฟลเดอร์ **Downloads**
2. รอจนเสร็จ (ไฟล์ใหญ่ อาจใช้ 10–60 นาที)
3. เปิด Finder → Downloads → ลากไฟล์ `.gguf` ไปใส่ `SSDMOE/models/`
   (เปิดโฟลเดอร์ได้เร็ว ๆ ด้วยคำสั่ง `open ~/SSDMOE/models`)

### 3.3 วิธีโหลด — แบบ B: ผ่าน Terminal (โหลดต่อได้ถ้าเน็ตหลุด)
```sh
cd ~/SSDMOE/models
curl -L -C - -o Qwen3.8-35B-A3B-Q3_K_M.gguf "https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF/resolve/main/Qwen3.8-35B-A3B-Q3_K_M.gguf"
```
ถ้าเน็ตหลุด รันคำสั่งเดิมซ้ำ จะโหลดต่อจากจุดเดิม (`-C -`)

### 3.4 เช็กว่าไฟล์ถูกที่
```sh
ls -lh ~/SSDMOE/models
```
ต้องเห็นไฟล์ `.gguf` ขนาดตรงกับตาราง (ถ้าเห็นแค่ไม่กี่ KB = โหลดไม่สำเร็จ ให้โหลดใหม่)

---

## 4. เปิดหน้า live (แชทในเบราว์เซอร์)

### 4.1 วิธีเปิด
```sh
cd ~/SSDMOE
./start.sh
```
- ระบบเลือกโมเดลไฟล์แรกในโฟลเดอร์ `models/` ให้อัตโนมัติ
- ถ้าจะระบุโมเดลเอง: `./start.sh models/ชื่อไฟล์.gguf`
- ประมาณ 8 วินาทีเบราว์เซอร์จะเปิด **http://127.0.0.1:8765** เอง (ถ้าไม่เปิด ให้พิมพ์ที่อยู่นี้ในเบราว์เซอร์เอง)
- การโหลดโมเดลครั้งแรกใช้ ~10–60 วินาที รอจนสถานะบนหน้าเว็บบอกว่าพร้อม

### 4.2 สิ่งที่ต้องรู้
- **ห้ามปิดหน้าต่าง Terminal** ระหว่างใช้งาน — Terminal คือตัวโปรแกรม หน้าเว็บเป็นแค่หน้าจอ
- **ปิดโปรแกรม**: กลับไปที่ Terminal แล้วกด `Ctrl + C`
- **เปิดครั้งต่อไป**: เปิด Terminal → `cd ~/SSDMOE && ./start.sh`
- หน้าเว็บเปิดได้เฉพาะในเครื่องตัวเอง (127.0.0.1) คนอื่นในเน็ตเข้าไม่ได้
- ปิด Chrome แท็บเยอะ ๆ / แอปหนัก ๆ ก่อน จะเร็วขึ้นมาก (แรมว่างมาก = cache ใหญ่ = เร็ว)

---

## 5. วิธีใช้หน้า live

| ส่วนบนหน้าจอ | ใช้ทำอะไร |
|---|---|
| **ช่องพิมพ์** | พิมพ์คำถาม · `Enter` = ส่ง · `Shift+Enter` = ขึ้นบรรทัดใหม่ |
| ปุ่ม **ถาม** | ส่งคำถาม |
| ปุ่ม **⏹ หยุด** | หยุดตอบกลางคัน (เก็บคำตอบที่ได้แล้วไว้) |
| ปุ่ม **🧠 คิด: ปิด/เปิด** | โหมดคิดก่อนตอบ — แนะนำเปิดสำหรับโค้ด/คำนวณ/ตรรกะ (ช้าลงแต่แม่นขึ้น) |
| ปุ่ม **ล้าง** | ล้างบทสนทนา เริ่มเรื่องใหม่ |
| ช่อง **สูงสุด** | จำนวน token สูงสุดต่อคำตอบ · `0` = ตอบจนจบ (ถ้ายาวเกิน context จะต่อให้เอง) |
| **เมนูเลือกโมเดล** | แสดงทุกไฟล์ใน `models/` พร้อมความเร็ว tok/s ที่วัดได้ · เลือกแล้วระบบสลับโมเดลให้ |
| ปุ่ม **▶ โหลด / ⏏ ปลดโมเดล** | โหลดโมเดลที่เลือก / ปลดออกจากแรมชั่วคราว (หน้าเว็บยังเปิดอยู่) |
| ปุ่ม **✕ ยกเลิกการโหลด** | ยกเลิกระหว่างสลับโมเดล |
| **แผนที่ expert** + ปุ่ม **ล้างแผนที่** | ภาพแสดงว่าโมเดลใช้ expert ส่วนไหน และส่วนไหนอยู่ใน cache (ดูเล่น/วัดผล) |
| ตัวเลขความเร็ว | tok/s จริงของคำตอบล่าสุด |

**เคล็ดลับ**
- คำถามแรกหลังเปิดจะช้ากว่าปกติ (cache ยังว่าง) คำถามต่อ ๆ ไปจะเร็วขึ้น
- คำตอบยาวมาก: ตั้ง "สูงสุด" = 0
- โมเดลไหนเร็วสุดในเครื่องคุณ ดูตัวเลข tok/s ในเมนูเลือกโมเดล (ระบบจำผลจริงไว้)

---

## 6. แชทใน Terminal (ไม่ใช้เบราว์เซอร์)
```sh
cd ~/SSDMOE/ssdmoe
python3 -I chat.py ../models/Qwen3.8-35B-A3B-Q3_K_M.gguf -- --ctx 4096
```
คำสั่งในแชท:
| คำสั่ง | ความหมาย |
|---|---|
| `/think` | สลับโหมดคิด |
| `/more` | ให้เขียนต่อ |
| `/save [ไฟล์]` | บันทึกคำตอบ/โค้ดล่าสุดเป็นไฟล์ |
| `/reset` | ล้างบทสนทนา |
| `/savestate ชื่อ` · `/loadstate ชื่อ` · `/states` | เก็บ/โหลดบทสนทนาลง SSD |
| `/quit` | ออก |

**อ่านเอกสารยาวครั้งเดียว แล้วถามได้ตลอด (ไม่ต้องอ่านใหม่)**
```sh
python3 -I chat.py ../models/<โมเดล>.gguf --doc รายงาน.txt --save-state รายงาน -- --ctx 17000
python3 -I chat.py ../models/<โมเดล>.gguf --load-state รายงาน -- --ctx 17000
```

---

## 7. อัปเดตเวอร์ชันใหม่
```sh
cd ~/SSDMOE
git pull
./install.sh
```
โมเดลในโฟลเดอร์ `models/` ไม่หาย ไม่ต้องโหลดใหม่

---

## 8. แก้ปัญหาที่พบบ่อย
| อาการ | วิธีแก้ |
|---|---|
| `git clone` ถาม Username/Password | ยังไม่ได้ล็อกอิน → ทำข้อ 2.2 (`gh auth login`) และเช็กว่ากดรับคำเชิญแล้ว |
| `repository not found` | ยังไม่ได้รับคำเชิญ หรือล็อกอินคนละบัญชี |
| `permission denied: ./install.sh` | รัน `chmod +x install.sh start.sh` แล้วลองใหม่ |
| `xcrun: error` / ไม่มี clang | `xcode-select --install` แล้วรัน `./install.sh` ใหม่ |
| `ไม่มีโมเดลในโฟลเดอร์ models/` | วางไฟล์ `.gguf` ใน `~/SSDMOE/models/` (ข้อ 3) |
| `not enough free memory` / ไม่ยอมเริ่ม | แรมว่างไม่พอ → ปิด Chrome/แอปอื่น หรือใช้โมเดลเล็กลง |
| ตอบอยู่แล้วหยุดเอง `[stopped: ...]` | ระบบกันเครื่องค้างทำงาน (แรมใกล้เต็ม) → ปิดแอปอื่นแล้วถามใหม่ |
| ช้ามาก (<5 tok/s) | ปิดแอปหนัก ๆ · ย้ายโมเดลไปไว้ SSD ภายในเครื่อง · ใช้ Q3_K_M แทน Q4 |
| หน้าเว็บเปิดไม่ขึ้น | ดูว่า Terminal ยังรันอยู่ไหม · พิมพ์ http://127.0.0.1:8765 เอง |
| `Address already in use` | มีตัวเก่าเปิดอยู่ → `pkill -f viz/server.py` แล้วเปิดใหม่ |

บันทึกของโปรแกรมอยู่ที่ `ssdmoe/logs/` (เช่น `guard.log` บอกเหตุผลที่ระบบกันเครื่องหยุดโปรแกรม)

**ระบบกันเครื่องค้าง 3 ชั้น**: ไม่ยอมเริ่มถ้าแรมไม่พอ → หยุดเองเมื่อใกล้ลิมิต → ตัวเฝ้าแยกต่างหากปิดโปรแกรมทันทีถ้า swap โต/แรมวิกฤต

---

## 9. ตัวเลือกขั้นสูง

**เปลี่ยนพอร์ต / ขนาด context**
```sh
cd ~/SSDMOE/ssdmoe
python3 -I viz/server.py ../models/<โมเดล>.gguf --port 8800 -- --ctx 16384
```

**ตัวเลือก engine** (ใส่หลัง `--`): `--cache-mb N` (ขนาด cache) · `--ctx N` · `--threads N` · `--spin-us N` ·
`--reserve-mb` · `--max-swap-growth-mb` · `--max-footprint-mb` · `--no-prefetch` · `--pf-mode 0|1|2` · `--pf-depth N` ·
`--skip-w W` · `--drop-rank N` · `--pack FILE` · `--trace FILE`

**ตั้งค่าเฉพาะโมเดล**: สร้างไฟล์ `models/<ชื่อโมเดล>.gguf.opts` ใส่ตัวเลือกบรรทัดละ 1 ตัว ระบบอ่านให้ทุกครั้งที่โหลดโมเดลนั้น

**โมเดล dense** (โมเดลธรรมดาที่ไม่ใช่ MoE): วางใน `models/dense/` ต้องติดตั้ง `brew install llama.cpp` ก่อน (หน้า live จะใช้ llama-server รันให้)

**เช็กตัวคำนวณ**: `cd ~/SSDMOE/ssdmoe && ./ssdmoe ../models/<โมเดล>.gguf --selftest`

**บอท Telegram**: ดู `ssdmoe/telegram/README.md`

**เครื่องมือ** (`ssdmoe/tools/`): `iobench.c` วัดความเร็ว SSD · `simcache.py` จำลอง cache · `probe.py`/`topk.py` ดูความน่าจะเป็นทีละคำ · `vocab_keep.py` ตัด vocab · `thermal_test.py` ทดสอบความร้อน

---

## English (short)
From-scratch C engine (no llama.cpp code): dense weights in a read-only mmap, MoE experts streamed from SSD (`pread` + `F_NOCACHE`)
into a RAM-sized LRU cache with next-layer prefetch, NEON kernels, P-core worker pool, 3-layer memory guard.
```sh
git clone https://github.com/GBsoul/SSDMOE.git && cd SSDMOE && ./install.sh   # build (+ optional model download)
./start.sh                                                                      # live chat page → http://127.0.0.1:8765
```
Put `.gguf` models in `models/`. Apple Silicon only.

## License
MIT — see `LICENSE`. `ssdmoe/iq3s_grid.h` is from ggml (MIT).
