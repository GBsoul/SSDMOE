#!/bin/bash
# SSDMOE: start the live chat page with a model from models/ and open the browser
cd "$(dirname "$0")"
[ -x ssdmoe/ssdmoe ] || { echo "ยังไม่ได้ติดตั้ง → รัน ./install.sh ก่อน"; exit 1; }
M="${1:-$(ls models/*.gguf 2>/dev/null | head -1)}"
[ -n "$M" ] || { echo "ไม่มีโมเดลในโฟลเดอร์ models/ → รัน ./install.sh หรือวางไฟล์ .gguf เอง"; exit 1; }
echo "▶️  โมเดล: $M  (ปิด Chrome/แอปหนัก ๆ ก่อนจะเร็วกว่า · กด Ctrl+C เพื่อหยุด)"
( sleep 8; open http://127.0.0.1:8765 ) &
cd ssdmoe && exec python3 -I viz/server.py "../$M" -- --ctx 8192
