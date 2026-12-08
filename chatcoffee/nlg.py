"""Natural Language Generation: every assistant reply in English, Malay and Chinese.

The dialogue manager never writes sentences directly. It chooses a template key
and parameters; render() returns {"en": ..., "ms": ..., "zh": ...}. The frontend
shows the version matching the customer's chosen INTERFACE language and can
re-display earlier replies when the language is switched, so changing language
never deletes the conversation. Drink names (Kopi O Peng, Teh Tarik...) are
proper product names and stay unchanged in every language.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

LANGS = ("en", "ms", "zh")
Text = Dict[str, str]

LABELS: Dict[str, Text] = {
    "Hot": {"en": "Hot", "ms": "Panas", "zh": "热"},
    "Warm": {"en": "Warm", "ms": "Suam", "zh": "温"},
    "Iced": {"en": "Iced", "ms": "Ais", "zh": "冰"},
    "Normal": {"en": "Normal sweetness", "ms": "Manis biasa", "zh": "正常甜"},
    "Less Sugar": {"en": "Less sugar", "ms": "Kurang manis", "zh": "少甜"},
    "Zero Sugar": {"en": "No sugar", "ms": "Tanpa gula", "zh": "无糖"},
    "Extra Sugar": {"en": "Extra sweet", "ms": "Lebih manis", "zh": "多甜"},
    "Condensed Milk": {"en": "Condensed milk", "ms": "Susu pekat", "zh": "炼奶"},
    "Evaporated Milk": {"en": "Evaporated milk", "ms": "Susu cair", "zh": "淡奶"},
    "None": {"en": "No milk", "ms": "Tanpa susu", "zh": "无奶"},
    "Normal Ice": {"en": "Normal ice", "ms": "Ais biasa", "zh": "正常冰"},
    "Less Ice": {"en": "Less ice", "ms": "Kurang ais", "zh": "少冰"},
    "No Ice": {"en": "No ice", "ms": "Tanpa ais", "zh": "去冰"},
    "ice_level": {"en": "ice level", "ms": "tahap ais", "zh": "冰量"},
    "temp_detail": {"en": "serving warmth", "ms": "kepanasan", "zh": "热饮温度"},
    "quantity": {"en": "quantity", "ms": "kuantiti", "zh": "数量"},
    "dairy_solids": {"en": "Dairy solids (lactose)", "ms": "Pepejal tenusu (laktosa)", "zh": "乳制品成分（乳糖）"},
    "temperature": {"en": "hot/iced choice", "ms": "pilihan panas/ais", "zh": "冷热选择"},
    "sweetness_level": {"en": "sweetness", "ms": "tahap manis", "zh": "甜度"},
    "milk_type": {"en": "milk option", "ms": "pilihan susu", "zh": "奶类选择"},
    "coffee": {"en": "coffee drinks", "ms": "minuman kopi", "zh": "咖啡饮品"},
    "tea": {"en": "tea drinks", "ms": "minuman teh", "zh": "茶饮"},
    "malt": {"en": "Milo & malt drinks", "ms": "minuman Milo & malt", "zh": "美禄麦芽饮品"},
    "all": {"en": "drinks", "ms": "minuman", "zh": "饮品"},
    "duitnow_qr": {"en": "DuitNow QR", "ms": "DuitNow QR", "zh": "DuitNow QR 扫码"},
    "tng_ewallet": {"en": "Touch 'n Go eWallet", "ms": "Touch 'n Go eWallet", "zh": "Touch 'n Go 电子钱包"},
    "card": {"en": "Card (Tap)", "ms": "Kad (Sentuh)", "zh": "银行卡（轻触）"},
}

T: Dict[str, Text] = {
    "welcome": {
        "en": "Hi! I'm your Coffee Assistant. Tell me what you'd like - in English, Malay, Chinese or a mix (e.g. \"kopi ais kurang manis\").",
        "ms": "Hai! Saya Pembantu Kopi anda. Beritahu saya minuman pilihan anda - dalam BM, English, Cina atau campur (cth. \"kopi ais kurang manis\").",
        "zh": "您好！我是咖啡助手。可以用中文、英文、马来文或混合语言告诉我您想喝什么（例如“kopi ais kurang manis”）。",
    },
    "greet": {
        "en": "Hello! What would you like to drink today?",
        "ms": "Hai! Nak minum apa hari ini?",
        "zh": "您好！今天想喝点什么？",
    },
    "thanks": {
        "en": "You're welcome! Enjoy your drink.",
        "ms": "Sama-sama! Selamat menikmati minuman anda.",
        "zh": "不客气！祝您喝得愉快。",
    },
    "ask_drink": {
        "en": "What would you like to drink? We have Kopi (from RM 3.20), Teh (RM 3.20), Teh O Limau (RM 3.20), Milo (RM 3.20), Cham (RM 3.70), Neslo (RM 3.70), White Coffee (RM 4.30) and Americano (RM 5.00). Tell me a drink name or ask for a recommendation!",
        "ms": "Nak minum apa? Kami ada Kopi (dari RM 3.20), Teh (RM 3.20), Teh O Limau (RM 3.20), Milo (RM 3.20), Cham (RM 3.70), Neslo (RM 3.70), White Coffee (RM 4.30) dan Americano (RM 5.00). Beritahu minuman atau minta cadangan!",
        "zh": "请问想喝什么？我们有 Kopi（RM 3.20 起）、Teh（RM 3.20）、Teh O Limau（RM 3.20）、Milo（RM 3.20）、Cham（RM 3.70）、Neslo（RM 3.70）、White Coffee（RM 4.30）和 Americano（RM 5.00）。可以直接点单或让我推荐！",
    },
    "ask_temperature": {
        "en": "{name} — Hot starts from RM {hot_price}, Iced starts from RM {iced_price}.{prefs_note} Would you like it Hot or Iced?",
        "ms": "{name} — Panas bermula dari RM {hot_price}, Ais dari RM {iced_price}.{prefs_note} Nak panas atau ais?",
        "zh": "{name}——热饮 RM {hot_price} 起，冰饮 RM {iced_price} 起。{prefs_note}请问要热的还是冰的？",
    },
    "classic_kopi_note": {
        "en": "Classic Kopi is traditional Malaysian black coffee with condensed milk (or choose evaporated/no milk).",
        "ms": "Kopi klasik ialah kopi hitam tradisional Malaysia dengan susu pekat (atau pilih susu cair/tanpa susu).",
        "zh": "经典 Kopi 是马来西亚传统咖啡配炼奶（也可选淡奶或无奶）。",
    },
    "order_summary": {
        "en": "Got it: {qty} x {name} ({options}). Price: RM {unit} each, total RM {total}. Nutrition: {calories} kcal, {sugar} g sugar, {caffeine} mg caffeine · Allergens: {allergens}. {next_prompt}",
        "ms": "Baik: {qty} x {name} ({options}). Harga: RM {unit} seunit, jumlah RM {total}. Nutrisi: {calories} kcal, {sugar} g gula, {caffeine} mg kafein · Alergen: {allergens}. {next_prompt}",
        "zh": "好的：{qty} 杯 {name}（{options}）。单价 RM {unit}，合计 RM {total}。营养：{calories} 千卡，糖 {sugar} 克，咖啡因 {caffeine} 毫克 · 过敏原：{allergens}。{next_prompt}",
    },
    "order_updated": {
        "en": "Updated: {qty} x {name} ({options}). Price: RM {unit} each, total RM {total}. Nutrition: {calories} kcal, {sugar} g sugar, {caffeine} mg caffeine · Allergens: {allergens}. {next_prompt}",
        "ms": "Dikemas kini: {qty} x {name} ({options}). Harga: RM {unit} seunit, jumlah RM {total}. Nutrisi: {calories} kcal, {sugar} g gula, {caffeine} mg kafein · Alergen: {allergens}. {next_prompt}",
        "zh": "已更新：{qty} 杯 {name}（{options}）。单价 RM {unit}，合计 RM {total}。营养：{calories} 千卡，糖 {sugar} 克，咖啡因 {caffeine} 毫克 · 过敏原：{allergens}。{next_prompt}",
    },
    "prompt_milk_type": {
        "en": "Milk options for {family}: {choices}. Which milk would you like, or say \"ok\" to pay?",
        "ms": "Pilihan susu untuk {family}: {choices}. Nak susu apa, atau sebut \"ok\" untuk bayar?",
        "zh": "{family} 可选奶类：{choices}。想选哪种奶，或说“ok”直接付款？",
    },
    "prompt_sweetness_level": {
        "en": "Sweetness options: {choices}. Any sugar preference, or say \"ok\" to pay?",
        "ms": "Pilihan manis: {choices}. Nak tahap manis apa, atau sebut \"ok\" untuk bayar?",
        "zh": "甜度可选：{choices}。需要调整甜度吗？或说“ok”直接付款？",
    },
    "prompt_ice_level": {
        "en": "Ice options: Normal Ice, Less Ice or No Ice? (Or say \"ok\" to pay.)",
        "ms": "Pilihan ais: Ais Biasa, Kurang Ais atau Tanpa Ais? (Atau sebut \"ok\" untuk bayar.)",
        "zh": "冰量可选：正常冰、少冰或去冰？（或说“ok”直接付款。）",
    },
    "prompt_temp_detail": {
        "en": "Serving warmth: Hot or Warm? (Or say \"ok\" to pay.)",
        "ms": "Kepanasan: Panas atau Suam? (Atau sebut \"ok\" untuk bayar.)",
        "zh": "温度可选：热或温？（或说“ok”直接付款。）",
    },
    "prompt_quantity": {
        "en": "How many cups (1-{max})? Or say \"ok\" to proceed to payment.",
        "ms": "Berapa cawan (1-{max})? Atau sebut \"ok\" untuk teruskan ke pembayaran.",
        "zh": "请问需要几杯（1-{max} 杯）？或说“ok”前往付款。",
    },
    "prompt_confirm": {
        "en": "Say \"confirm\" or \"pay\" to proceed to payment, or tell me what you'd like to change.",
        "ms": "Sebut \"sahkan\" atau \"bayar\" untuk terus ke pembayaran, atau beritahu jika mahu ubah apa-apa.",
        "zh": "说“确认”或“付款”即可前往支付，或告诉我还想修改什么。",
    },
    "extra_ice_note": {
        "en": "Note: Normal Ice is already our full standard ice level.",
        "ms": "Nota: Ais Biasa ialah tahap ais penuh standard kami.",
        "zh": "提示：正常冰已是本机最高标准冰量。",
    },
    "out_of_menu_milk_note": {
        "en": "Note: this kiosk only offers Condensed Milk, Evaporated Milk or No Milk (no oat/soy/fresh milk).",
        "ms": "Nota: kiosk ini hanya menyediakan Susu Pekat, Susu Cair atau Tanpa Susu (tiada susu oat/soya/segar).",
        "zh": "提示：本机仅提供炼奶、淡奶或无奶（暂不提供燕麦奶/豆奶/鲜奶）。",
    },
    "adjusted": {
        "en": "Note: {family} is not available with that {slots}, so I picked the closest option on our menu.",
        "ms": "Nota: {family} tiada dengan {slots} itu, jadi saya pilih pilihan terdekat dalam menu.",
        "zh": "提示：{family} 没有该{slots}，已为您选择菜单上最接近的选项。",
    },
    "qty_capped": {
        "en": "This machine makes up to {max} cups per order, so I've set the quantity to {max}.",
        "ms": "Mesin ini boleh buat sehingga {max} cawan setiap pesanan, jadi kuantiti ditetapkan kepada {max}.",
        "zh": "本机每单最多制作 {max} 杯，已将数量设为 {max}。",
    },
    "modify_what": {
        "en": "Sure - what would you like to change: the drink, hot/iced, sweetness, milk or quantity?",
        "ms": "Boleh - nak tukar apa: minuman, panas/ais, tahap manis, susu atau kuantiti?",
        "zh": "好的——想修改什么：饮品、冷热、甜度、奶类还是数量？",
    },
    "modify_no_order": {
        "en": "There's no order to change yet. What would you like to drink?",
        "ms": "Belum ada pesanan untuk ditukar. Nak minum apa?",
        "zh": "目前还没有订单可修改。请问想喝什么？",
    },
    "price_item": {
        "en": "{name} is RM {price}.",
        "ms": "{name} berharga RM {price}.",
        "zh": "{name} 的价格是 RM {price}。",
    },
    "offer_declined": {
        "en": "No problem. What would you like to drink?",
        "ms": "Tak apa. Nak minum apa?",
        "zh": "没问题。请问想喝什么？",
    },
    "offer_declined_keep": {
        "en": "No problem, your order stays as {name}. Say \"ok\" when you are ready to pay.",
        "ms": "Tak apa, pesanan anda kekal {name}. Sebut \"ok\" bila sedia untuk bayar.",
        "zh": "没问题，您的订单仍是 {name}。准备好付款时请说“好”。",
    },
    "price_item_offer": {
        "en": "{name} is RM {price}. Would you like to order it?",
        "ms": "{name} berharga RM {price}. Nak pesan?",
        "zh": "{name} 的价格是 RM {price}。要点这一杯吗？",
    },
    "price_range": {
        "en": "Our drinks cost from RM {min} to RM {max}. Which drink would you like to check?",
        "ms": "Harga minuman kami dari RM {min} hingga RM {max}. Minuman mana yang nak disemak?",
        "zh": "我们的饮品价格从 RM {min} 到 RM {max}。想查询哪一款？",
    },
    "price_current": {
        "en": "Your current order is {qty} x {name}, total RM {total}.",
        "ms": "Pesanan semasa anda: {qty} x {name}, jumlah RM {total}.",
        "zh": "您当前的订单：{qty} 杯 {name}，合计 RM {total}。",
    },
    "reco_results": {
        "en": "I found {count} {group}{constraint}. {picks} Tap Select on the screen to customise.",
        "ms": "Saya jumpa {count} {group}{constraint}. {picks} Tekan Pilih pada skrin untuk ubah suai.",
        "zh": "为您找到 {count} 款{group}{constraint}。{picks} 可在屏幕上点击“选择”进行定制。",
    },
    "reco_none": {
        "en": "Sorry, none of our {group} are{constraint}. The cheapest is {cheapest} at RM {cheapest_price}. You can change the budget on the screen.",
        "ms": "Maaf, tiada {group}{constraint}. Yang paling murah ialah {cheapest} pada harga RM {cheapest_price}. Anda boleh ubah bajet di skrin.",
        "zh": "抱歉，没有符合条件的{group}{constraint}。最便宜的是 {cheapest}，RM {cheapest_price}。您可以在屏幕上调整预算。",
    },
    "reco_healthy": {
        "en": "Here are lower-sugar choices (8 g sugar or less), ranked lowest sugar & calories first.",
        "ms": "Ini pilihan rendah gula (8 g gula atau kurang), disusun daripada gula & kalori terendah.",
        "zh": "以下是低糖饮品（含糖 8 克或以下），按糖分和热量从低到高排列。",
    },
    "reco_low_calorie": {
        "en": "Here are our lightest low-calorie choices (70 kcal or less), ranked lowest calories first.",
        "ms": "Ini pilihan paling rendah kalori (70 kcal atau kurang), disusun daripada kalori terendah.",
        "zh": "以下是低热量轻盈之选（70 千卡或以下），按热量从低到高排列。",
    },
    "reco_lactose_free": {
        "en": "Here are strictly dairy-free & lactose-free drinks (excluding Milo and Neslo, which contain dairy solids).",
        "ms": "Ini minuman bebas tenusu & laktosa sepenuhnya (tidak termasuk Milo dan Neslo yang mengandungi pepejal tenusu).",
        "zh": "以下是完全不含乳制品/乳糖的饮品（已排除本身含乳粉的 Milo 和 Neslo）。",
    },
    "reco_gluten_free": {
        "en": "Here are gluten-free choices (all drinks except Milo and Neslo, which contain barley malt).",
        "ms": "Ini pilihan bebas gluten (semua minuman kecuali Milo dan Neslo yang mengandungi malt barli).",
        "zh": "以下是无麸质饮品（除含大麦麦芽的 Milo 和 Neslo 外均可选择）。",
    },
    "reco_low_caffeine": {
        "en": "We don't have 0 mg decaf drinks, so here are our lightest-caffeine, non-coffee picks (Milo has the lowest at 25 mg, Teh & Teh O Limau have 50 mg).",
        "ms": "Kami tiada minuman 0 mg kafein, jadi ini pilihan bukan kopi paling rendah kafein (Milo paling rendah 25 mg, Teh & Teh O Limau 50 mg).",
        "zh": "本机暂不提供 0 毫克无因饮品，以下是非咖啡的低咖啡因选择（Milo 最低仅 25 毫克，Teh 和 Teh O Limau 为 50 毫克）。",
    },
    "reco_signature": {
        "en": "Here are our Malaysian Kopitiam signature favourites!",
        "ms": "Ini minuman signature Kopitiam kegemaran ramai!",
        "zh": "为您推荐马来西亚南洋茶室招牌饮品！",
    },
    "reco_beginner": {
        "en": "For first-timers, these smooth classic Kopitiam picks are great to start with:",
        "ms": "Untuk yang baru pertama kali cuba, ini pilihan klasik yang paling sesuai:",
        "zh": "如果是第一次尝试，以下经典顺口的人气饮品最适合入门：",
    },
    "reco_simple": {
        "en": "Here are our classic, simple Kopitiam drinks:",
        "ms": "Ini minuman Kopitiam klasik yang paling mudah & ringkas:",
        "zh": "以下是本机经典简单的南洋传统饮品：",
    },
    "reco_cheapest": {
        "en": "Here are our most affordable drinks, starting from RM 3.20:",
        "ms": "Ini minuman paling murah kami, bermula dari RM 3.20:",
        "zh": "以下是最实惠的饮品，RM 3.20 起：",
    },
    "reco_most_expensive": {
        "en": "Here are our highest-priced premium & iced picks:",
        "ms": "Ini pilihan minuman berharga tertinggi kami:",
        "zh": "以下是价格最高的几款冰饮/精选饮品：",
    },
    "reco_strong_caffeine": {
        "en": "Need an energy boost? Here are our strongest, highest-caffeine picks:",
        "ms": "Perlukan tenaga? Ini pilihan paling pekat dan tinggi kafein:",
        "zh": "需要提神吗？以下是咖啡因含量最高的几款饮品：",
    },
    "reco_mild_sweet": {
        "en": "Not a fan of bitter drinks? Here are smooth, milder & creamy picks:",
        "ms": "Tak suka pahit? Ini pilihan yang lebih lembut, manis & berkrim:",
        "zh": "不喜欢太苦的话，这几款顺滑微甜的饮品很适合您：",
    },
    "reco_refreshing": {
        "en": "Cooling down on a warm day? Here are our refreshing iced drinks:",
        "ms": "Cuaca panas? Ini minuman ais yang menyegarkan:",
        "zh": "天气热想解渴？以下是清爽的冰饮推荐：",
    },
    "reco_warming": {
        "en": "Great for cool or rainy weather — here are our comforting hot drinks:",
        "ms": "Sesuai untuk cuaca sejuk atau hujan — ini minuman panas yang menyamankan:",
        "zh": "下雨或天冷时最适合喝热的，为您推荐以下暖胃热饮：",
    },
    "menu_opened": {
        "en": "Here's our menu. Tap a drink to customise it.",
        "ms": "Ini menu kami. Tekan minuman untuk ubah suai.",
        "zh": "这是我们的菜单，点选饮品即可定制。",
    },
    "review_order": {
        "en": "Your order: {qty} x {name} ({options}). Price: RM {unit} each, total RM {total}. Nutrition: {calories} kcal, {sugar} g sugar, {caffeine} mg caffeine · Allergens: {allergens}. Say \"confirm\" or \"pay\" to proceed.",
        "ms": "Pesanan anda: {qty} x {name} ({options}). Harga: RM {unit} seunit, jumlah RM {total}. Nutrisi: {calories} kcal, {sugar} g gula, {caffeine} mg kafein · Alergen: {allergens}. Sebut \"sahkan\" atau \"bayar\" untuk teruskan.",
        "zh": "您的订单：{qty} 杯 {name}（{options}）。单价 RM {unit}，合计 RM {total}。营养：{calories} 千卡，糖 {sugar} 克，咖啡因 {caffeine} 毫克 · 过敏原：{allergens}。说“确认”或“付款”即可继续。",
    },
    "review_empty": {
        "en": "Your order is empty. What would you like to drink?",
        "ms": "Pesanan anda masih kosong. Nak minum apa?",
        "zh": "您的订单还是空的。请问想喝什么？",
    },
    "payment_methods": {
        "en": "This kiosk is cashless: DuitNow QR, Touch 'n Go eWallet, GrabPay, Boost, ShopeePay and contactless Visa/Mastercard. (In this prototype the payment step is simulated.)",
        "ms": "Kiosk ini tanpa tunai: DuitNow QR, Touch 'n Go eWallet, GrabPay, Boost, ShopeePay dan Visa/Mastercard tanpa sentuh. (Dalam prototaip ini pembayaran adalah simulasi.)",
        "zh": "本机仅支持无现金支付：DuitNow QR、Touch 'n Go 电子钱包、GrabPay、Boost、ShopeePay 及 Visa/Mastercard 感应卡。（本原型中的付款为模拟流程。）",
    },
    "payment_open": {
        "en": "Opening payment: RM {total}. Choose a payment method on the screen.",
        "ms": "Membuka pembayaran: RM {total}. Pilih kaedah bayaran di skrin.",
        "zh": "正在打开付款页面：RM {total}。请在屏幕上选择付款方式。",
    },
    "payment_need_order": {
        "en": "Please choose a drink first, then I can take you to payment.",
        "ms": "Sila pilih minuman dahulu, kemudian saya bawa anda ke pembayaran.",
        "zh": "请先选择饮品，然后再前往付款。",
    },
    "payment_need_temperature": {
        "en": "Almost there - hot or iced for your {name}? Then you can pay.",
        "ms": "Hampir siap - {name} nak panas atau ais? Selepas itu boleh bayar.",
        "zh": "快好了——{name} 要热的还是冰的？选好后就能付款。",
    },
    "payment_pending": {
        "en": "Please complete the payment on the screen (or say \"card\", \"tng\", \"duitnow\", or \"confirm\"). Your drink starts once payment is confirmed.",
        "ms": "Sila lengkapkan pembayaran di skrin (atau sebut \"card\", \"tng\", \"duitnow\", atau \"sahkan\"). Minuman akan dibuat selepas bayaran disahkan.",
        "zh": "请在屏幕上完成付款（或说出“card”、“tng”、“duitnow”或“确认”），确认付款后即开始制作。",
    },
    "payment_method_selected": {
        "en": "Selected {method}. Tap Confirm payment or say \"confirm\" to start brewing.",
        "ms": "Dipilih: {method}. Tekan Sahkan pembayaran atau sebut \"sahkan\" untuk mula membancuh.",
        "zh": "已选择 {method}。请点击“确认付款”或说“确认”即可开始制作。",
    },
    "payment_confirmed": {
        "en": "Payment confirmed ({method})! Starting to brew your {qty} x {name}.",
        "ms": "Pembayaran disahkan ({method})! Mula menyediakan {qty} x {name} anda.",
        "zh": "付款已确认（{method}）！正在为您制作 {qty} 杯 {name}。",
    },
    "already_paid": {
        "en": "This order is already paid - your drink is being prepared.",
        "ms": "Pesanan ini sudah dibayar - minuman anda sedang disediakan.",
        "zh": "此订单已付款，饮品正在制作中。",
    },
    "confirm_nothing": {
        "en": "There's nothing to confirm yet. What would you like to drink?",
        "ms": "Belum ada apa-apa untuk disahkan. Nak minum apa?",
        "zh": "目前还没有可确认的订单。请问想喝什么？",
    },
    "cancel_done": {
        "en": "Your order has been cancelled. What would you like instead?",
        "ms": "Pesanan anda telah dibatalkan. Nak minum apa pula?",
        "zh": "订单已取消。想换成什么呢？",
    },
    "cancel_nothing": {
        "en": "There's no active order to cancel.",
        "ms": "Tiada pesanan aktif untuk dibatalkan.",
        "zh": "目前没有可取消的订单。",
    },
    "cancel_too_late": {
        "en": "This order is already paid and being prepared, so it can't be cancelled at the kiosk.",
        "ms": "Pesanan ini sudah dibayar dan sedang disediakan, jadi tidak boleh dibatalkan di kiosk.",
        "zh": "此订单已付款并在制作中，无法在本机取消。",
    },
    "home": {
        "en": "Back to the start screen. What would you like?",
        "ms": "Kembali ke skrin utama. Nak minum apa?",
        "zh": "已返回首页。请问想喝什么？",
    },
    "health_caffeine": {
        "en": "{name} has about {caffeine} mg of caffeine.",
        "ms": "{name} mengandungi kira-kira {caffeine} mg kafein.",
        "zh": "{name} 约含 {caffeine} 毫克咖啡因。",
    },
    "health_no_caffeine": {
        "en": "{name} has no caffeine according to our menu data.",
        "ms": "{name} tiada kafein mengikut data menu kami.",
        "zh": "根据菜单资料，{name} 不含咖啡因。",
    },
    "health_milk": {
        "en": "{name} is made with {milk} (contains dairy/lactose).",
        "ms": "{name} dibuat dengan {milk} (mengandungi tenusu/laktosa).",
        "zh": "{name} 使用{milk}（含乳制品/乳糖）。",
    },
    "health_milk_trace": {
        "en": "{name} has no added condensed or evaporated milk, but the malt/chocolate mix still contains dairy solids (lactose).",
        "ms": "{name} tidak ditambah susu pekat atau susu cair, tetapi serbuk malt/coklatnya masih mengandungi pepejal tenusu (laktosa).",
        "zh": "{name} 没有额外添加炼奶或淡奶，但麦芽/巧克力粉本身仍含有乳制品成分（乳糖）。",
    },
    "health_no_milk": {
        "en": "{name} has no milk and no lactose according to our menu data.",
        "ms": "{name} tiada susu dan tiada laktosa mengikut data menu kami.",
        "zh": "根据菜单资料，{name} 不含牛奶和乳糖。",
    },
    "health_sugar": {
        "en": "{name} has {sugar} g of sugar and {calories} kcal.",
        "ms": "{name} mengandungi {sugar} g gula dan {calories} kcal.",
        "zh": "{name} 含糖 {sugar} 克，热量 {calories} 千卡。",
    },
    "health_allergen": {
        "en": "Allergen information for {name}: {allergens}.",
        "ms": "Maklumat alergen untuk {name}: {allergens}.",
        "zh": "{name} 的过敏原信息：{allergens}。",
    },
    "health_gluten": {
        "en": "{name} contains gluten (barley malt).",
        "ms": "{name} mengandungi gluten (malt barli).",
        "zh": "{name} 含麸质（大麦麦芽）。",
    },
    "health_no_gluten": {
        "en": "{name} is gluten-free according to our menu data.",
        "ms": "{name} bebas gluten mengikut data menu kami.",
        "zh": "根据菜单资料，{name} 不含麸质。",
    },
    "health_full": {
        "en": "{name}: {calories} kcal, {sugar} g sugar, {caffeine} mg caffeine, {milk}. Allergens: {allergens}.",
        "ms": "{name}: {calories} kcal, {sugar} g gula, {caffeine} mg kafein, {milk}. Alergen: {allergens}.",
        "zh": "{name}：{calories} 千卡，含糖 {sugar} 克，咖啡因 {caffeine} 毫克，{milk}。过敏原：{allergens}。",
    },
    "health_ingredients": {
        "en": "{name}: {description}",
        "ms": "{name}: {description}",
        "zh": "{name}：{description}",
    },
    "health_missing": {
        "en": "Sorry, our menu data has no {field} information for {name}.",
        "ms": "Maaf, data menu kami tiada maklumat {field} untuk {name}.",
        "zh": "抱歉，菜单资料中没有 {name} 的{field}信息。",
    },
    "health_need_item": {
        "en": "Which drink would you like to know about? You can also ask for low-sugar or milk-free drinks.",
        "ms": "Minuman mana yang anda ingin tahu? Anda juga boleh minta minuman rendah gula atau tanpa susu.",
        "zh": "想了解哪一款饮品？也可以询问低糖或无奶饮品。",
    },
    "out_of_scope": {
        "en": "Sorry, I can only help with this coffee kiosk - drinks, prices, ingredients, your order and payment.",
        "ms": "Maaf, saya hanya boleh bantu tentang kiosk kopi ini - minuman, harga, bahan, pesanan dan pembayaran.",
        "zh": "抱歉，我只能协助本咖啡机的相关事项：饮品、价格、成分、订单和付款。",
    },
    "fallback": {
        "en": "Sorry, I didn't quite catch that. Try \"kopi ais kurang manis\", \"coffee below RM5\" or \"how much is white coffee?\".",
        "ms": "Maaf, saya kurang faham. Cuba \"kopi ais kurang manis\", \"kopi bawah RM5\" atau \"white coffee berapa?\".",
        "zh": "抱歉，我没听明白。可以试试“kopi ais kurang manis”、“RM5 以下的咖啡”或“白咖啡多少钱？”。",
    },
    "sorry_prefix": {"en": "Sorry about that.", "ms": "Maaf ya.", "zh": "抱歉。"},
    "learned_alias": {
        "en": "Thanks! In this session I'll read \"{slang}\" as \"{meaning}\". I've also sent it to staff for review before everyone can use it.",
        "ms": "Terima kasih! Dalam sesi ini saya akan faham \"{slang}\" sebagai \"{meaning}\". Ia juga dihantar kepada staf untuk semakan sebelum digunakan untuk semua.",
        "zh": "谢谢！本次会话中我会把“{slang}”理解为“{meaning}”，并已提交给工作人员审核，通过后才会对所有人生效。",
    },
    "alias_rejected": {
        "en": "Sorry, I can't learn that: {reason}",
        "ms": "Maaf, saya tidak boleh belajar itu: {reason}",
        "zh": "抱歉，无法学习：{reason}",
    },
    "prep_status": {
        "en": "Your {name} is being prepared. It will be ready in a few seconds.",
        "ms": "{name} anda sedang disediakan. Akan siap dalam beberapa saat.",
        "zh": "您的 {name} 正在制作中，几秒后就好。",
    },
    "new_order_started": {
        "en": "Starting a new order.",
        "ms": "Memulakan pesanan baharu.",
        "zh": "开始新订单。",
    },
    "one_drink_type": {
        "en": "Each order is for one type of drink, so I've started with {name}. You can order the next drink after this one.",
        "ms": "Setiap pesanan untuk satu jenis minuman, jadi saya mulakan dengan {name}. Anda boleh pesan minuman seterusnya selepas ini.",
        "zh": "每单只能点一种饮品，已先为您选择 {name}，完成后可以再点下一杯。",
    },
    "one_drink_type_keep": {
        "en": "Each order at this single-cup kiosk is for one drink type at a time, so your current order stays {current}. Say \"change to {requested}\" to switch, or complete this order first and order {requested} next.",
        "ms": "Setiap pesanan di kiosk satu cawan ini hanya untuk satu jenis minuman, jadi pesanan semasa kekal {current}. Sebut \"tukar ke {requested}\" untuk tukar, atau selesaikan pesanan ini dahulu.",
        "zh": "本单杯机器每单仅限一种饮品，当前订单仍保留为 {current}。如需更换请说“换成 {requested}”，或先完成本单后再点 {requested}。",
    },
    "faq_surcharge": {
        "en": "Hot drinks start from RM 3.20; Iced adds RM 0.80 for ice and chilled cup. Compared to No Milk (O), Condensed Milk adds RM 0.50 and Evaporated Milk (C) adds RM 0.70.",
        "ms": "Minuman panas bermula dari RM 3.20; Ais tambah RM 0.80. Berbanding Tanpa Susu (O), Susu Pekat tambah RM 0.50 dan Susu Cair (C) tambah RM 0.70.",
        "zh": "热饮 RM 3.20 起；冰饮加 RM 0.80。相比无奶（O），加炼奶加 RM 0.50，加淡奶（C）加 RM 0.70。",
    },
    "faq_cham": {
        "en": "Cham (Yuan Yang) is a classic Malaysian blend of Kopi (coffee) and Teh (tea) with milk — bold yet smooth! Hot Cham starts from RM 3.70 and Iced Cham from RM 4.50.",
        "ms": "Cham (Yuan Yang) ialah campuran klasik Kopi dan Teh dengan susu — pekat dan seimbang! Cham Panas dari RM 3.70, Cham Ais dari RM 4.50.",
        "zh": "Cham（鸳鸯）是马来西亚经典的咖啡加红茶特调，既有咖啡醇香又带茶香顺滑。热饮 RM 3.70 起，冰饮 RM 4.50 起。",
    },
    "faq_kopi_compare": {
        "en": "Kopi = black coffee + condensed milk + sugar (from RM 3.70); Kopi O = black coffee + no milk (from RM 3.20); Kopi C = black coffee + evaporated milk + sugar (from RM 3.90).",
        "ms": "Kopi = kopi + susu pekat + gula (dari RM 3.70); Kopi O = kopi tanpa susu (dari RM 3.20); Kopi C = kopi + susu cair + gula (dari RM 3.90).",
        "zh": "Kopi = 咖啡 + 炼奶 + 糖（RM 3.70 起）；Kopi O = 黑咖啡无奶（RM 3.20 起）；Kopi C = 咖啡 + 淡奶 + 糖（RM 3.90 起）。",
    },
    "faq_kopitiam_terms": {
        "en": "Kopitiam terms: Peng = Iced, Panas = Hot, O = No Milk, C = Evaporated Milk, Siu Dai = Less Sugar, Ga Dai = Extra Sugar, Kosong = No Sugar (and no milk if bare Kopi/Teh Kosong).",
        "ms": "Istilah Kopitiam: Peng = Ais, Panas = Panas, O = Tanpa Susu, C = Susu Cair, Siu Dai = Kurang Manis, Ga Dai = Lebih Manis, Kosong = Tanpa Gula (dan tanpa susu untuk Kopi/Teh Kosong).",
        "zh": "南洋茶室术语：Peng = 冰，Panas = 热，O = 无奶，C = 淡奶，Siu Dai（少甜）= 少糖，Ga Dai = 多糖，Kosong = 无糖（单点 Kopi/Teh Kosong 也不加奶）。",
    },
    "faq_out_of_menu": {
        "en": "We don't carry {asked} — this Kopitiam kiosk serves 8 drinks (Kopi, Teh, Cham, Milo, White Coffee, Neslo, Teh O Limau, Americano) with Condensed Milk, Evaporated Milk or No Milk. Closest match: {suggestion}.",
        "ms": "Kami tidak menyediakan {asked} — kiosk Kopitiam ini menawarkan 8 minuman (Kopi, Teh, Cham, Milo, White Coffee, Neslo, Teh O Limau, Americano) dengan Susu Pekat, Susu Cair atau Tanpa Susu. Pilihan paling hampir: {suggestion}.",
        "zh": "本机暂不提供 {asked} —— 我们供应 8 款南洋饮品（Kopi、Teh、Cham、Milo、White Coffee、Neslo、Teh O Limau、Americano），配炼奶、淡奶或无奶。最接近的推荐：{suggestion}。",
    },
    "faq_prep_time": {
        "en": "Once payment is confirmed, your drink takes about {secs} seconds to brew and dispense.",
        "ms": "Selepas pembayaran disahkan, minuman anda siap dalam kira-kira {secs} saat.",
        "zh": "确认付款后，饮品大约需要 {secs} 秒现调完成。",
    },
    "faq_cup_packaging": {
        "en": "Every order is served in a single takeaway cup. Hot drinks include a sip lid; iced drinks include a lid and straw at the dispenser side tray.",
        "ms": "Setiap pesanan dihidang dalam satu cawan bawa pulang. Minuman panas disertakan penutup; minuman ais ada penutup dan penyedut minuman di dulang sisi.",
        "zh": "每份订单均采用单杯外带杯：热饮配有直饮杯盖，冰饮配有杯盖与吸管（位于出杯口旁托盘）。",
    },
    "faq_collection": {
        "en": "Once the screen shows \"Your order is ready!\", please collect your cup directly from the front dispenser chute.",
        "ms": "Apabila skrin memaparkan \"Pesanan anda sudah siap!\", sila ambil minuman anda terus di ruang pengeluaran hadapan.",
        "zh": "当屏幕显示“您的饮品已完成！”时，请直接从前方出杯口取走饮品。",
    },
    "faq_payment_receipt": {
        "en": "This kiosk is cashless (DuitNow QR, Touch 'n Go, GrabPay, Boost, ShopeePay, contactless Card). Prices shown are final (prototype simulated payment; the order summary screen acts as your receipt). If QR fails to scan, switch to another e-wallet or Card.",
        "ms": "Kiosk ini tanpa tunai (DuitNow QR, Touch 'n Go, GrabPay, Boost, ShopeePay, Kad tanpa sentuh). Harga dipaparkan adalah muktamad (pembayaran simulasi; skrin ringkasan berfungsi sebagai resit). Jika QR gagal diimbas, cuba e-dompet lain atau Kad.",
        "zh": "本机仅支持无现金支付（DuitNow QR、Touch 'n Go、GrabPay、Boost、ShopeePay、感应银行卡）。所示价格为最终价（原型模拟付款，订单汇总页即为凭证）。如二维码无法扫描，请切换其他电子钱包或银行卡。",
    },
}

CONSTRAINT: Dict[str, Text] = {
    "below": {"en": " below RM {v}", "ms": " bawah RM {v}", "zh": "，价格低于 RM {v}"},
    "within": {"en": " at RM {v} or less", "ms": " RM {v} ke bawah", "zh": "，价格在 RM {v} 以内"},
    "above": {"en": " above RM {v}", "ms": " atas RM {v}", "zh": "，价格高于 RM {v}"},
    "iced": {"en": " (iced)", "ms": " (ais)", "zh": "（冰饮）"},
    "hot": {"en": " (hot)", "ms": " (panas)", "zh": "（热饮）"},
    "lactose_free": {"en": " lactose-free", "ms": " bebas laktosa", "zh": "，无乳糖"},
    "gluten_free": {"en": " gluten-free", "ms": " bebas gluten", "zh": "，无麸质"},
    "low_sugar": {"en": " low-sugar", "ms": " rendah gula", "zh": "，低糖"},
    "low_calorie": {"en": " low-calorie", "ms": " rendah kalori", "zh": "，低热量"},
    "low_caffeine": {"en": " low-caffeine", "ms": " rendah kafein", "zh": "，低咖啡因"},
}


def money(value: float) -> str:
    return f"{float(value):.2f}"


def _pick(value, lang: str):
    if isinstance(value, dict) and set(value) & set(LANGS):
        return value.get(lang, value.get("en", ""))
    return value


def render(key: str, **params) -> Text:
    template = T[key]
    out = {}
    for lang in LANGS:
        values = {k: _pick(v, lang) for k, v in params.items()}
        out[lang] = template[lang].format(**values)
    return out


def join(*parts: Optional[Text]) -> Text:
    parts = [p for p in parts if p]
    out = {}
    for lang in LANGS:
        sep = "" if lang == "zh" else " "
        out[lang] = sep.join(p[lang] for p in parts if p.get(lang)).strip()
    return out


def label(value: Optional[str]) -> Text:
    if value is None:
        return {lang: "" for lang in LANGS}
    return LABELS.get(value, {lang: str(value) for lang in LANGS})


def join_labels(values: Iterable[Optional[str]]) -> Text:
    vals = [v for v in values if v]
    return {lang: ("、" if lang == "zh" else ", ").join(label(v)[lang] for v in vals) for lang in LANGS}


def constraint_text(budget: dict, temperature: Optional[str] = None, include_diet: bool = False) -> Text:
    parts = []
    if budget.get("max_price") is not None:
        kind = "within" if budget.get("max_inclusive") else "below"
        parts.append({lang: CONSTRAINT[kind][lang].format(v=money(budget["max_price"])) for lang in LANGS})
    if budget.get("min_price") is not None:
        parts.append({lang: CONSTRAINT["above"][lang].format(v=money(budget["min_price"])) for lang in LANGS})
    if include_diet:
        for key in ("lactose_free", "gluten_free", "low_sugar", "low_calorie", "low_caffeine"):
            if budget.get(key):
                parts.insert(0, CONSTRAINT[key])
    if temperature in ("Hot", "Iced"):
        parts.insert(0, CONSTRAINT["iced" if temperature == "Iced" else "hot"])
    return {lang: "".join(p[lang] for p in parts) for lang in LANGS}
