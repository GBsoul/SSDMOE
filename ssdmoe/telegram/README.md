# Telegram bot → ssdmoe หน้า live
1. คุยกับ @BotFather ใน Telegram → /newbot → ได้ token เช่น `123456:ABC...`
2. เปิดหน้า live ก่อน (viz/server.py :8767)
3. รัน: `TELEGRAM_BOT_TOKEN=<token> python3 -I telegram/bot.py` → ส่ง /start หาบอท → ดู chat id ใน log/ข้อความตอบ
4. ล็อกเฉพาะคุณ: รันใหม่ด้วย `TELEGRAM_ALLOWED=<chat id>` ด้วย
ใช้ stdlib ล้วน ไม่ต้องติดตั้งอะไร · ตอบแบบแก้ข้อความเดิมทุก 1.5 วิ · ท้ายข้อความบอกจำนวนคำ/เวลา/tok/s
