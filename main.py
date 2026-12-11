import os, io, threading
import telebot
from PIL import Image
import google.generativeai as genai
from flask import Flask

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
bot = telebot.TeleBot(TELEGRAM_TOKEN)
genai.configure(api_key=GEMINI_KEY)
model = genai.GenerativeModel("gemini-2.5-flash-image")
user_photos = {}
app = Flask(__name__)
@app.route('/')
def home():
    return "Bot is running!"

@bot.message_handler(commands=['start'])
def start(m):
    bot.reply_to(m, "আসসালামু আলাইকুম! আমি Jova Photo AI 📸\n\nছবি পাঠাও, তারপর লিখো কেমন এডিট চাও।")

@bot.message_handler(content_types=['photo'])
def get_photo(m):
    file_info = bot.get_file(m.photo[-1].file_id)
    downloaded = bot.download_file(file_info.file_path)
    user_photos[m.chat.id] = downloaded
    bot.reply_to(m, "ছবি পাইছি! ✅\nএখন লিখো কেমন এডিট চাও?")

@bot.message_handler(func=lambda m: True)
def edit_photo(m):
    if m.chat.id not in user_photos:
        bot.reply_to(m, "আগে একটা ছবি পাঠাও।")
        return
    bot.reply_to(m, "এডিট করতেছি... একটু দাঁড়াও ⏳")
    try:
        img = Image.open(io.BytesIO(user_photos[m.chat.id]))
        response = model.generate_content([m.text, img])
        out_img = None
        for part in response.candidates[0].content.parts:
            if hasattr(part, 'inline_data') and part.inline_data:
                out_img = part.inline_data.data
        if out_img:
            bot.send_photo(m.chat.id, out_img, caption="হইয়া গেছে! 😍")
        else:
            bot.reply_to(m, "এইবার এডিট হয় নাই, আবার চেষ্টা করো।")
    except Exception as e:
        print(e)
        bot.reply_to(m, "একটু সমস্যা হইছে, আবার চেষ্টা করো।")

def run_flask():
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

if __name__ == "__main__":
    threading.Thread(target=run_flask, daemon=True).start()
    print("Bot চালু...")
    bot.polling()
