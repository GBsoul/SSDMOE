#!/bin/bash
# SSDMOE installer: check Mac → build engine → (optional) download a model → ready
set -e
cd "$(dirname "$0")"

[ "$(uname -m)" = "arm64" ] || { echo "⛔ ต้องเป็น Mac ชิป Apple Silicon (M1 ขึ้นไป) เท่านั้น"; exit 1; }
if ! xcode-select -p >/dev/null 2>&1; then
  echo "⚠️  ยังไม่มี Xcode Command Line Tools → กำลังเปิดหน้าติดตั้ง กด Install แล้วรัน ./install.sh ใหม่"
  xcode-select --install || true; exit 1
fi

echo "🔨 build engine..."
( cd ssdmoe && clang -O3 -mcpu=native -x objective-c -fobjc-arc -fblocks -Wall -Wno-unused-function -framework Metal -framework Foundation -o ssdmoe ssdmoe.c )
echo "✅ build สำเร็จ: ssdmoe/ssdmoe"

mkdir -p models
if ls models/*.gguf >/dev/null 2>&1; then
  echo "✅ มีโมเดลแล้ว: $(ls models/*.gguf | head -1)"
else
  RAM=$(( $(sysctl -n hw.memsize) / 1073741824 ))
  if [ "$RAM" -ge 16 ]; then
    URL="https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF/resolve/main/Qwen3.8-35B-A3B-Q3_K_M.gguf"; F="Qwen3.8-35B-A3B-Q3_K_M.gguf"; SZ="17.7 GB"
  else
    URL="https://huggingface.co/inclusionAI/Ling-mini-2.0-GGUF/resolve/main/Ling-mini-2.0-Q4_K_M.gguf"; F="Ling-mini-2.0-Q4_K_M.gguf"; SZ="9.9 GB"
  fi
  echo "แรม ${RAM} GB → โมเดลแนะนำ: $F ($SZ) จาก Hugging Face"
  read -r -p "ดาวน์โหลดเลยไหม? [y/N] " a
  if [ "$a" = "y" ] || [ "$a" = "Y" ]; then
    curl -L --fail -C - --retry 5 -o "models/$F.part" "$URL" && mv "models/$F.part" "models/$F"
    if [ "$RAM" -ge 16 ] && [ ! -e "models/$F.opts" ]; then   # measured faster on a 16 GB M2 Pro; remove "--drop-rank 6" for exact output
      printf '%s\n' "# SSDMOE recommended settings" --drop-rank 6 --evict lfu --no-prefetch > "models/$F.opts"
    fi
    echo "✅ โหลดเสร็จ: models/$F"
  else
    echo "ข้ามการโหลด — วางไฟล์ .gguf เองในโฟลเดอร์ models/ ได้"
  fi
fi
echo
echo "🎉 พร้อมใช้: ./start.sh   (เปิดหน้าแชท http://127.0.0.1:8767)"
