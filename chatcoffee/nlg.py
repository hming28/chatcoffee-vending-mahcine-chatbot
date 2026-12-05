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
        "en": "What would you like to drink? We have Kopi, Teh, Cham, Milo, White Coffee, Neslo, Teh O Limau and Americano.",
        "ms": "Nak minum apa? Kami ada Kopi, Teh, Cham, Milo, White Coffee, Neslo, Teh O Limau dan Americano.",
        "zh": "请问想喝什么？我们有 Kopi、Teh、Cham、Milo、White Coffee、Neslo、Teh O Limau 和 Americano。",
    },
    "ask_temperature": {
        "en": "{name} - would you like it hot or iced?",
        "ms": "{name} - nak panas atau ais?",
        "zh": "{name}——要热的还是冰的？",
    },
    "order_summary": {
        "en": "Got it: {qty} x {name} ({options}). Total RM {total}. Say \"pay\" or tap Review Order when you're ready.",
        "ms": "Baik: {qty} x {name} ({options}). Jumlah RM {total}. Sebut \"bayar\" atau tekan Semak Pesanan bila sedia.",
        "zh": "好的：{qty} 杯 {name}（{options}）。合计 RM {total}。准备好后请说“付款”或点击“查看订单”。",
    },
    "order_updated": {
        "en": "Updated: {qty} x {name} ({options}). Total RM {total}.",
        "ms": "Dikemas kini: {qty} x {name} ({options}). Jumlah RM {total}.",
        "zh": "已更新：{qty} 杯 {name}（{options}）。合计 RM {total}。",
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
        "en": "I found {count} {group}{constraint}. They're on the screen - tap Select on the one you like.",
        "ms": "Saya jumpa {count} {group}{constraint}. Lihat di skrin - tekan Pilih pada yang anda suka.",
        "zh": "为您找到 {count} 款{group}{constraint}，已显示在屏幕上，点“选择”即可。",
    },
    "reco_none": {
        "en": "Sorry, none of our {group} are{constraint}. The cheapest is {cheapest} at RM {cheapest_price}. You can change the budget on the screen.",
        "ms": "Maaf, tiada {group}{constraint}. Yang paling murah ialah {cheapest} pada harga RM {cheapest_price}. Anda boleh ubah bajet di skrin.",
        "zh": "抱歉，没有符合条件的{group}{constraint}。最便宜的是 {cheapest}，RM {cheapest_price}。您可以在屏幕上调整预算。",
    },
    "reco_healthy": {
        "en": "Here are lower-sugar choices (8 g sugar or less) from our menu.",
        "ms": "Ini pilihan rendah gula (8 g gula atau kurang) daripada menu kami.",
        "zh": "以下是菜单中含糖量较低（8 克或以下）的选择。",
    },
    "reco_lactose_free": {
        "en": "Here are drinks without milk/lactose, according to our menu data.",
        "ms": "Ini minuman tanpa susu/laktosa, berdasarkan data menu kami.",
        "zh": "根据菜单资料，以下饮品不含牛奶/乳糖。",
    },
    "menu_opened": {
        "en": "Here's our menu. Tap a drink to customise it.",
        "ms": "Ini menu kami. Tekan minuman untuk ubah suai.",
        "zh": "这是我们的菜单，点选饮品即可定制。",
    },
    "review_order": {
        "en": "Your order: {qty} x {name} ({options}). Total RM {total}.",
        "ms": "Pesanan anda: {qty} x {name} ({options}). Jumlah RM {total}.",
        "zh": "您的订单：{qty} 杯 {name}（{options}）。合计 RM {total}。",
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
        "en": "{name}: {calories} kcal, {sugar} g sugar, {caffeine} mg caffeine, {milk}.",
        "ms": "{name}: {calories} kcal, {sugar} g gula, {caffeine} mg kafein, {milk}.",
        "zh": "{name}：{calories} 千卡，含糖 {sugar} 克，咖啡因 {caffeine} 毫克，{milk}。",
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
}

CONSTRAINT: Dict[str, Text] = {
    "below": {"en": " below RM {v}", "ms": " bawah RM {v}", "zh": "，价格低于 RM {v}"},
    "within": {"en": " at RM {v} or less", "ms": " RM {v} ke bawah", "zh": "，价格在 RM {v} 以内"},
    "above": {"en": " above RM {v}", "ms": " atas RM {v}", "zh": "，价格高于 RM {v}"},
    "iced": {"en": " (iced)", "ms": " (ais)", "zh": "（冰饮）"},
    "hot": {"en": " (hot)", "ms": " (panas)", "zh": "（热饮）"},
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


def constraint_text(budget: dict, temperature: Optional[str] = None) -> Text:
    parts = []
    if budget.get("max_price") is not None:
        kind = "within" if budget.get("max_inclusive") else "below"
        parts.append({lang: CONSTRAINT[kind][lang].format(v=money(budget["max_price"])) for lang in LANGS})
    if budget.get("min_price") is not None:
        parts.append({lang: CONSTRAINT["above"][lang].format(v=money(budget["min_price"])) for lang in LANGS})
    if temperature in ("Hot", "Iced"):
        parts.insert(0, CONSTRAINT["iced" if temperature == "Iced" else "hot"])
    return {lang: "".join(p[lang] for p in parts) for lang in LANGS}
