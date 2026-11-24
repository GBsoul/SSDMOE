# build a long needle-in-a-haystack prompt: python3 -I tools/longprompt.py MODEL TARGET_TOKENS OUT.txt
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chat
model, target, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tok = chat.Tokenizer(model); rnd = random.Random(7)
prov = ["เชียงใหม่", "ขอนแก่น", "ภูเก็ต", "สงขลา", "นครราชสีมา", "อุบลราชธานี", "ระยอง", "เพชรบุรี", "น่าน", "ตรัง"]
item = ["ข้าวสาร", "กาแฟ", "ผ้าไหม", "ทุเรียน", "ยางพารา", "มะม่วง", "ปลาทู", "เครื่องปั้นดินเผา"]
def para(i):
    p, it = rnd.choice(prov), rnd.choice(item)
    return (f"บันทึกวันที่ {i}: ร้านสาขา{p}รับ{it}เข้ามา {rnd.randint(10, 900)} หน่วย ขายออกไป {rnd.randint(5, 800)} หน่วย "
            f"อากาศวันนี้ {rnd.choice(['แดดจัด', 'ฝนตกปรอยๆ', 'ครึ้มฟ้าครึ้มฝน', 'ลมแรง'])} อุณหภูมิประมาณ {rnd.randint(22, 38)} องศา "
            f"พนักงานมา {rnd.randint(3, 15)} คน ลูกค้าส่วนใหญ่ถามเรื่อง{rnd.choice(item)} และการจัดส่ง\n")
needle = "หมายเหตุสำคัญ: รหัสเปิดตู้เซฟของสำนักงานใหญ่คือ 4729-ทอง และคนที่ถือกุญแจสำรองคือคุณมาลี\n"
question = "\n\nจากบันทึกทั้งหมดด้านบน รหัสเปิดตู้เซฟของสำนักงานใหญ่คืออะไร และใครถือกุญแจสำรอง? ตอบสั้นๆ"
paras = []; n = 0; i = 1
while n < target:
    paras.append(para(i)); n += len(tok.encode(paras[-1])); i += 1
paras.insert(len(paras) // 2, needle)
text = "".join(paras) + question
open(out, "w", encoding="utf-8").write(text)
print("paragraphs", len(paras), "tokens", len(tok.encode(text)))
