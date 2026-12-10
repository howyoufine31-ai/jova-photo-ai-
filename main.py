import os
import telebot
from PIL import Image
import io
import google.generativeai as genai

TELEGRAM_TOKEN = "তোমার_Telegram_Bot_Token_এখানে"
GEMINI_KEY = "তোমার_Gemini_API_Key_এখানে"

bot = telebot.TeleBot(TELEGRAM_TOKEN)
genai.configure(api_key=GEMINI_KEY)
model = genai.GenerativeModel("gemini-2.5-flash-image")
user_photos = {}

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
    except:
        bot.reply_to(m, "একটু সমস্যা হইছে, আবার চেষ্টা করো।")

print("Bot চালু...")
bot.polling()
