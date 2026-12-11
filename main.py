@bot.message_handler(func=lambda m: True)
def edit_photo(m):
    if m.chat.id not in user_photos:
        bot.reply_to(m, "আগে একটা ছবি পাঠাও।")
        return
    bot.reply_to(m, "এডিট করতেছি... একটু দাঁড়াও ⏳")
    try:
        img = Image.open(io.BytesIO(user_photos[m.chat.id]))
        response = model.generate_content([m.text, img])
        print("Gemini response:", response)
        out_img = None
        if response.candidates:
            for part in response.candidates[0].content.parts:
                data = getattr(part, 'inline_data', None) or getattr(part, 'blob', None)
                if data:
                    out_img = data.data
                    break
        if out_img:
            bot.send_photo(m.chat.id, out_img, caption="হইয়া গেছে! 😍")
        else:
            print("No image in response, text:", getattr(response, 'text', 'no text'))
            bot.reply_to(m, "এইবার এডিট হয় নাই, আবার চেষ্টা করো।")
    except Exception as e:
        print("ERROR:", e)
        bot.reply_to(m, f"Error: {e}")
