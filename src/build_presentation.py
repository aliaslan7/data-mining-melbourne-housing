# -*- coding: utf-8 -*-
"""
Sunum üretici: outputs/results.json ve outputs/figures/* dosyalarından PPTX hazırlar.

Kullanım (önce run_project.py çalışmış olmalı):
    python src/build_presentation.py --ad "Ad Soyad" --no "2211504000" --out outputs/Veri_Madenciligi_Proje_Sunumu.pptx

Not: Slaytlardaki yorum cümleleri sayılara bakılarak otomatik üretilir. Sunumdan önce
hepsini okuyup kendi cümlelerinle düzenle; hoca bunları senden isteyecek.
"""
import os, json, argparse
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--ad", default="Ad Soyad")
ap.add_argument("--no", default="Öğrenci No")
ap.add_argument("--res", default="outputs/results.json")
ap.add_argument("--out", default="outputs/Veri_Madenciligi_Proje_Sunumu.pptx")
args = ap.parse_args()

R = json.load(open(args.res, encoding="utf-8"))
BASE = os.path.dirname(os.path.abspath(args.res))
ROOT = os.path.dirname(BASE)

NAVY, BLUE, GREY, RED = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x3B, 0x6F, 0xB6), RGBColor(0x55, 0x55, 0x55), RGBColor(0xC0, 0x50, 0x4D)
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5


def fig(name):
    p = R["figures"][name]
    return p if os.path.isabs(p) and os.path.exists(p) else os.path.join(ROOT, p) if os.path.exists(os.path.join(ROOT, p)) else os.path.join(BASE, "figures", name + ".png")


def new_slide(title, sub=None):
    s = prs.slides.add_slide(BLANK)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.14), Inches(12.3), Inches(0.7))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size, p.font.bold, p.font.color.rgb = Pt(28), True, RGBColor(255, 255, 255)
    if sub:
        t2 = s.shapes.add_textbox(Inches(0.5), Inches(1.0), Inches(12.3), Inches(0.4))
        q = t2.text_frame.paragraphs[0]
        q.text = sub
        q.font.size, q.font.italic, q.font.color.rgb = Pt(14), True, GREY
    return s


def bullets(slide, items, left=0.5, top=1.5, width=12.3, height=5.5, size=18):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        lvl = 0
        if isinstance(it, tuple):
            lvl, it = it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = ("• " if lvl == 0 else "– ") + it
        p.level = lvl
        p.font.size = Pt(size - 2 * lvl)
        p.space_after = Pt(6)
    return tb


def picture(slide, path, left, top, max_w, max_h):
    if not os.path.exists(path):
        return
    w, h = Image.open(path).size
    sc = min(max_w / w, max_h / h)
    pw, ph = w * sc, h * sc
    slide.shapes.add_picture(path, Inches(left + (max_w - pw) / 2), Inches(top + (max_h - ph) / 2),
                             Inches(pw), Inches(ph))


def table(slide, header, rows, left, top, width, height, size=11, col_w=None):
    gs = slide.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top), Inches(width), Inches(height))
    t = gs.table
    for j, h in enumerate(header):
        c = t.cell(0, j)
        c.text = str(h)
        c.text_frame.paragraphs[0].font.size = Pt(size)
        c.text_frame.paragraphs[0].font.bold = True
    for i, r in enumerate(rows, start=1):
        for j, v in enumerate(r):
            c = t.cell(i, j)
            c.text = str(v)
            c.text_frame.paragraphs[0].font.size = Pt(size)
    if col_w:
        for j, w in enumerate(col_w):
            t.columns[j].width = Inches(w)
    return t


def note(slide, text, top=6.55, size=14, color=GREY):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(top), Inches(12.3), Inches(0.8))
    tb.text_frame.word_wrap = True
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size, p.font.color.rgb = Pt(size), color


def f0(x):
    return f"{x:,.0f}".replace(",", ".")


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def pct(a, b):
    return (b / a - 1) * 100


B, F = R["baseline"], R["final"]
meta = R["meta"]
abl = {r["Deney"]: r for r in R["ablation"]}
extra = R["extra"]


def grp(name):
    return [r for r in extra if r["Yöntem grubu"] == name]


# --------------------------------------------------------------- 1. Başlık
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
tb = s.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.7), Inches(3.5))
tf = tb.text_frame
tf.word_wrap = True
lines = [("Melbourne Konut Fiyatlarının Tahmini", 40, True), ("Veri Ön İşlemenin Gradient Boosting Regresyonuna Etkisi", 26, False),
         ("", 12, False), (f"{args.ad} – {args.no}", 22, False),
         ("Bandırma Onyedi Eylül Üniversitesi • Bilgisayar Mühendisliği • Veri Madenciliği Dersi", 16, False),
         ("Ders Sorumlusu: Dr. Öğr. Üyesi Bahar Milani • 2026–2027 Güz", 16, False)]
for i, (t, sz, b) in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.text = t
    p.font.size, p.font.bold, p.font.color.rgb = Pt(sz), b, RGBColor(255, 255, 255)

# --------------------------------------------------------------- 2. Problem ve amaç
s = new_slide("Problemin Tanımı ve Projenin Amacı")
bullets(s, [
    "Problem türü: Regresyon. Hedef değişken: konutun satış fiyatı (Price, AUD).",
    "Algoritma: Gradient Boosting Regression (GradientBoostingRegressor).",
    "Amaç: veri ön işleme yöntemlerinin model performansı üzerindeki etkisini deneysel olarak göstermek.",
    "Deney I: ham veriyle (yalnızca zorunlu düzenlemelerle) model eğitimi → baseline.",
    "Deney II: temizleme, dönüştürme, normalizasyon, özellik seçimi sonrası aynı model.",
    "Her iki deneyde aynı model, aynı parametreler, aynı eğitim/test ayrımı ve aynı ölçütler kullanıldı.",
    "Ölçütler: MAE, MSE, RMSE, R².",
])

# --------------------------------------------------------------- 3. Veri seti
s = new_slide("Veri Setinin Kaynağı ve Genel Özellikleri")
bullets(s, [
    "Kaynak: Kaggle – Melbourne Housing Snapshot (dansbecker/melbourne-housing-snapshot), dosya: melb_data.csv.",
    f"{f0(meta['n_rows'])} konut satışı, {meta['n_cols']} sütun (20 öznitelik + hedef: Price).",
    f"Eğitim/test ayrımı: %80 / %20 (rastgele, sabit tohum {meta['seed']}) → {f0(meta['n_train'])} eğitim, {f0(meta['n_test'])} test kaydı.",
    "Öznitelik türleri: nominal (Suburb, Type, Method, SellerG, CouncilArea, Regionname), oran (Price, Distance, Landsize, BuildingArea), "
    "sayım (Rooms, Bedroom2, Bathroom, Car), aralık (Date, YearBuilt, Lattitude, Longtitude).",
    "Sayısal, kategorik ve tarih türünde karışık yapı; birden çok yüksek kardinaliteli kategorik sütun.",
], size=17)

# --------------------------------------------------------------- 4. Problemler
P = R["problems"]
s = new_slide("Veri Setindeki Mevcut Problemler")
miss = P["Eksik değer (sütun bazında)"]
bullets(s, [
    f"Eksik değer: toplam {f0(P['Toplam eksik hücre'])} hücre → " + ", ".join(f"{k}: {f0(v)}" for k, v in miss.items()),
    f"Aykırı değerler (1,5×IQR): " + ", ".join(f"{k}: {v}" for k, v in P["IQR aykırı değer sayısı"].items() if v > 300),
    f"Geçersiz değerler: BuildingArea ≤ 0 → {P['Geçersiz BuildingArea (<=0)']} kayıt; YearBuilt < 1800 (ör. 1196) → {P['Geçersiz YearBuilt (<1800 veya satıştan sonra)']} kayıt; Landsize = 0 → {f0(P['Landsize = 0'])} kayıt (çoğu daire/townhouse)",
    f"Tutarsız veri: Rooms ile Bedroom2 değerleri {P['Rooms != Bedroom2 (tutarsız)']} kayıtta farklı; Rooms–Bedroom2 korelasyonu 0,94 (fazlalık)",
    "Aşırı çarpık dağılımlar: " + ", ".join(f"{k} ({v})" for k, v in P["Çarpıklığı |1|'den büyük sütunlar"].items() if abs(v) > 1.3),
    f"Yüksek kardinalite: Suburb {P['Yüksek kardinalite']['Suburb']}, SellerG {P['Yüksek kardinalite']['SellerG']}, Address {f0(P['Yüksek kardinalite']['Address'])} farklı değer",
    "Farklı ölçekler: Price ~10⁶, Landsize 0–433.014, Rooms 1–10; farklı türler: sayısal, kategorik, tarih",
    f"Tekrarlanan kayıt: {P['Tekrarlanan kayıt']} (bu veri setinde yok)",
], size=15)

# --------------------------------------------------------------- 5. İstatistik
s = new_slide("İstatistiksel Analiz: Merkezi Eğilim ve Yayılım")
want = ["Price", "Distance", "Landsize", "BuildingArea", "YearBuilt"]
rows = []
for r in R["stats"]:
    if r["Sütun"] in want:
        rows.append([r["Sütun"], f0(r["Ortalama"]), f0(r["Ağırlıklı ort. (w=Rooms)"]), f0(r["Kırpılmış ort. (%10)"]), f0(r["Medyan"]),
                     f0(r["Mod"]), f0(r["Std"]), f0(r["IQR"]), f3(r["Çarpıklık"])])
table(s, ["Sütun", "Ortalama", "Ağırl. ort.", "Kırp. ort.", "Medyan", "Mod", "Std", "IQR", "Çarpıklık"], rows, 0.5, 1.4, 12.3, 2.6, 13)
pr = next(r for r in R["stats"] if r["Sütun"] == "Price")
la = next(r for r in R["stats"] if r["Sütun"] == "Landsize")
bullets(s, [
    f"Price: ortalama ({f0(pr['Ortalama'])}) medyandan ({f0(pr['Medyan'])}) büyük ve çarpıklık {f3(pr['Çarpıklık'])} → sağa çarpık; birkaç pahalı konut ortalamayı yukarı çekiyor.",
    f"Landsize: çarpıklık {f3(la['Çarpıklık'])}, ortalama {f0(la['Ortalama'])} ama medyan {f0(la['Medyan'])} → birkaç çok büyük arsa dağılımı bozuyor (aykırı değer).",
    "Ağırlıklı (oda sayısı ağırlığıyla) ve %10 kırpılmış ortalama, uç değerlerin etkisini azaltarak medyana yaklaşır.",
    "Ayrıntılı tablo (varyans, ort. mutlak sapma, Q1/Q3, beş sayı özeti, basıklık): outputs/tables/02_istatistik_ozet_ham.csv",
], top=4.2, height=2.8, size=15)

# --------------------------------------------------------------- 6. Normallik / korelasyon / ki-kare
s = new_slide("Normal Dağılım, Korelasyon ve Ki-Kare Analizi")
nm = {r["Sütun"]: r for r in R["normality"]}
cs = R["chi_square"]
bullets(s, [
    "Normallik (D'Agostino K² testi): " + "; ".join(f"{k}: p={v['p-değeri']:.2g}" for k, v in nm.items()) +
    " → hiçbirinde p > 0,05 değil; ham dağılımlar normal değil.",
    f"log(Price) çarpıklığı {f3(nm['log1p(Price)']['Çarpıklık'])} (ham: {f3(nm['Price']['Çarpıklık'])}); log dönüşümü dağılımı simetrikleştiriyor (Q-Q plot).",
    "Korelasyon/kovaryans matrisleri: Rooms–Bedroom2 r ≈ 0,94 (fazlalık). Price ile en ilişkili: Rooms (0,50), Bathroom (0,47), Car (0,24); YearBuilt (−0,32) ve Distance (−0,16) ters yönlü. BuildingArea ham veride yalnızca 0,09 (uç değerler korelasyonu bozuyor).",
    "Ki-kare ve Cramér's V (kategorik): " + "; ".join(f"{c['Değişken 1']}–{c['Değişken 2']}: V={c['Cramér\'s V']:.2f}" for c in cs[:4]),
    "Regionname–CouncilArea çok yüksek ilişkili (V ≈ 0,81): biri diğerini büyük ölçüde kapsıyor, kategorik fazlalık.",
], size=16)

# --------------------------------------------------------------- 7. Temel görselleştirme
s = new_slide("Veri Görselleştirme: Temel Yöntemler", "Histogram, boxplot, quantile/Q-Q plot")
picture(s, fig("01_histogramlar_ham"), 0.3, 1.45, 6.3, 3.6)
picture(s, fig("02_boxplotlar_ham"), 6.7, 1.45, 6.3, 3.6)
picture(s, fig("03_quantile_qq"), 0.3, 5.0, 12.7, 2.2)
s = new_slide("Veri Görselleştirme: Temel Yöntemler (devam)", "Scatter plot, scatter matrix, bar chart, heatmap")
picture(s, fig("04_scatter"), 0.3, 1.45, 6.3, 2.5)
picture(s, fig("06_bar_chart"), 6.7, 1.45, 6.3, 2.5)
picture(s, fig("05_scatter_matrix"), 0.3, 3.95, 4.0, 3.4)
picture(s, fig("07_heatmap_korelasyon_eksik"), 4.4, 3.95, 8.6, 3.4)

s = new_slide("Veri Görselleştirme: İleri Düzey Yöntemler", "Pixel-oriented, parallel coordinates, geometrik projeksiyon, hiyerarşik özet")
picture(s, fig("08_pixel_oriented"), 0.3, 1.45, 6.4, 3.0)
picture(s, fig("09_parallel_coordinates"), 6.8, 1.45, 6.2, 3.0)
picture(s, fig("10_geo_projeksiyon"), 0.3, 4.5, 4.2, 2.9)
picture(s, fig("11_hiyerarsik_ozet"), 4.6, 4.5, 8.4, 2.9)

# --------------------------------------------------------------- 9. Benzerlik / uzaklık
s = new_slide("Benzerlik ve Uzaklık Ölçümleri", "40 kayıtlık örnek: Öklid, Manhattan, Minkowski, Supremum, Kosinüs, Gower, Basit eşleştirme, Jaccard")
picture(s, fig("12_uzaklik_matrisleri"), 0.3, 1.5, 8.0, 4.0)
picture(s, fig("13_uzaklik_uyum"), 8.4, 1.5, 4.6, 4.0)
ag = {r["Ölçüt"]: r for r in R["distance_agreement"]}
note(s, f"Öklid ile Minkowski(p=3) sıralaması neredeyse aynı (ρ={ag['Öklid']['Minkowski (p=3)']:.2f}); Gower karma veriyi birlikte ele aldığı için "
        f"yalnızca sayısal ölçütlerden farklı komşuluk verir (Öklid ile ρ={ag['Öklid']['Gower (karma)']:.2f}). Ölçüm seçimi, benzer kayıt ve aykırı kayıt tespitini değiştirir.", 5.7, 15)

# --------------------------------------------------------------- 10. Algoritma
s = new_slide("Seçilen Problem ve Algoritma: Gradient Boosting Regression")
gp = meta["gb_params"]
bullets(s, [
    "Çok sayıda sığ karar ağacını sırayla ekler; her yeni ağaç, önceki toplamın artık hatasına (gradyan) uydurulur.",
    f"n_estimators={gp['n_estimators']}: ağaç sayısı • learning_rate={gp['learning_rate']}: her ağacın katkısının ölçeği • max_depth={gp['max_depth']}: ağaç derinliği • random_state={gp['random_state']}",
    "Parametreler iki deneyde aynıdır (varsayılan değerler); değiştirilen tek şey veridir.",
    "Ağaç tabanlı olduğu için ölçeklemeye duyarsızdır ve doğrusal olmayan ilişkileri yakalar.",
    f"Değerlendirme: aynı {f0(meta['n_test'])} kayıtlık test seti, MAE / MSE / RMSE / R².",
    "Veri sızıntısı önlemi: doldurma, ölçekleme, kodlama, özellik seçimi ve PCA yalnızca eğitim verisinden öğrenilir, teste uygulanır.",
], size=17)

# --------------------------------------------------------------- 11. Deney I
s = new_slide("Deney I: Ön İşleme Öncesi Model (Baseline)")
bullets(s, [
    "Yalnızca zorunlu düzenlemeler: Address ve Date sütunları atıldı, kategorikler sıra kodlandı (OrdinalEncoder), eksikler −1 ile dolduruldu.",
    f"Eğitim: {f0(B['Eğitim kaydı'])} kayıt, {B['Özellik sayısı']} özellik.",
], height=1.2, size=15)
table(s, ["Ölçüt", "Değer"], [["MAE", f0(B["MAE"])], ["MSE", f0(B["MSE"])], ["RMSE", f0(B["RMSE"])], ["R²", f3(B["R2"])],
                              ["Eğitim süresi (sn)", f3(B["Eğitim süresi (sn)"])]], 0.5, 2.8, 4.0, 2.6, 14)
picture(s, fig("27_gercek_vs_tahmin_hata"), 4.8, 2.5, 8.3, 3.5)
note(s, "Test setindeki en pahalı %5 konutta ortalama hata (gerçek − tahmin) +617 bin AUD: model pahalı konutları olduğundan düşük tahmin ediyor (sağa çarpık hedef).", 6.3, 14)

# --------------------------------------------------------------- 12. Uygulanan yöntemler
cfg = meta["final_cfg"]
lg = meta["prep_log"]
s = new_slide("Uygulanan Veri Ön İşleme Yöntemleri")
bullets(s, [
    f"Temizleme: geçersiz değerler NaN yapıldı (BuildingArea≤0: {lg.get('geçersiz BuildingArea -> NaN')}, YearBuilt: {lg.get('geçersiz YearBuilt -> NaN')}); tekrar kayıt kontrolü; kategorik boşlukları temizleme.",
    "Eksik değer: sayısal sütunlarda eğitim medyanı + '_missing' göstergeleri (BuildingArea, YearBuilt); CouncilArea için 'Unknown'.",
    "Aykırı değer: eğitimden öğrenilen 3×IQR sınırlarında kırpma (Landsize, BuildingArea, Rooms, Bedroom2, Bathroom, Car).",
    "Özellik üretme/dönüştürme: sale_year, sale_month, house_age, rooms_minus_bed2, bath_per_room, log(Landsize), log(BuildingArea), log oranı.",
    "Kodlama: Type/Method/Regionname → one-hot; Suburb/SellerG/CouncilArea → sıklık kodlaması (eğitim sıklıkları).",
    "Normalizasyon: Z-Score (Min-Max ve Decimal Scaling ek deneyde karşılaştırıldı).",
    f"Özellik seçimi: |r|>0,9 fazlalık ayıklama + karşılıklı bilgi (MI) ile %95 bilgiyi taşıyan {lg.get('seçilen özellik sayısı')} özellik.",
    "Ek deneylerde: PCA (%95), equal-width/equal-frequency ayrıklaştırma, SRSWOR/SRSWR/katmanlı örnekleme, KNN ile eksik tamamlama.",
], size=15)

# --------------------------------------------------------------- 13. Her yöntemin etkisi
s = new_slide("Her Yöntemin Model Performansına Etkisi (Adım Adım)")
rows = [[k, f0(v["MAE"]), f0(v["RMSE"]), f3(v["R2"]), v["Özellik sayısı"]] for k, v in abl.items()]
table(s, ["Adım (kümülatif)", "MAE", "RMSE", "R²", "Özellik"], rows, 0.5, 1.4, 6.2, 3.2, 12, [3.3, 0.8, 0.8, 0.7, 0.6])
picture(s, fig("29_ablation"), 6.8, 1.4, 6.3, 3.2)
steps = list(abl.values())
bullets(s, [
    f"Temizleme: RMSE {f0(steps[0]['RMSE'])} → {f0(steps[1]['RMSE'])} ({pct(steps[0]['RMSE'], steps[1]['RMSE']):+.1f}%). Özellik üretme + kodlama: MAE {pct(steps[1]['MAE'], steps[2]['MAE']):+.1f}%, RMSE {pct(steps[1]['RMSE'], steps[2]['RMSE']):+.1f}%.",
    f"Normalizasyon: RMSE {pct(steps[2]['RMSE'], steps[3]['RMSE']):+.2f}% → ağaç tabanlı model ölçeğe duyarsız, fark ihmal edilebilir.",
    f"MI ile özellik seçimi: RMSE {pct(steps[3]['RMSE'], steps[4]['RMSE']):+.1f}% (özellik sayısı {steps[3]['Özellik sayısı']} → {steps[4]['Özellik sayısı']}). PCA: RMSE {pct(steps[4]['RMSE'], steps[5]['RMSE']):+.1f}% → belirgin bilgi kaybı.",
], top=4.8, height=2.5, size=14)

# --------------------------------------------------------------- 14. Deney II
s = new_slide("Deney II: Ön İşleme Sonrası Model")
bullets(s, [f"Aynı model, aynı parametreler, aynı {f0(meta['n_test'])} test kaydı. Eğitim: {f0(F['Eğitim kaydı'])} kayıt, {F['Özellik sayısı']} özellik."],
        width=4.1, height=0.9, size=15)
table(s, ["Ölçüt", "Değer"], [["MAE", f0(F["MAE"])], ["MSE", f0(F["MSE"])], ["RMSE", f0(F["RMSE"])], ["R²", f3(F["R2"])],
                              ["Eğitim süresi (sn)", f3(F["Eğitim süresi (sn)"])]], 0.5, 2.4, 4.0, 2.6, 14)
picture(s, fig("31_ozellik_onemleri"), 4.8, 1.6, 8.3, 5.2)

# --------------------------------------------------------------- 15. Karşılaştırma
s = new_slide("Deney I ve Deney II Karşılaştırması")
cmp_rows = [[m, f0(B[m]) if m != "R2" else f3(B[m]), f0(F[m]) if m != "R2" else f3(F[m]),
             (f"{pct(B[m], F[m]):+.2f}%" if m != "R2" else f"{F[m] - B[m]:+.4f}")] for m in ["MAE", "MSE", "RMSE", "R2"]]
cmp_rows.append(["Eğitim süresi (sn)", f3(B["Eğitim süresi (sn)"]), f3(F["Eğitim süresi (sn)"]), f"{pct(B['Eğitim süresi (sn)'], F['Eğitim süresi (sn)']):+.0f}%"])
cmp_rows.append(["Özellik sayısı", B["Özellik sayısı"], F["Özellik sayısı"], ""])
table(s, ["Ölçüt", "Deney I", "Deney II", "Değişim"], cmp_rows, 0.5, 1.4, 5.8, 3.0, 13)
picture(s, fig("28_metrik_karsilastirma"), 6.4, 1.3, 6.7, 2.2)
picture(s, fig("32_egitim_suresi"), 6.4, 3.5, 2.5, 1.9)
better = F["RMSE"] < B["RMSE"]
note(s, ("Ön işleme sonrası hata ölçütleri düştü, R² arttı." if better else
         f"Ön işleme sonrası performans artmadı: RMSE {pct(B['RMSE'], F['RMSE']):+.1f}%, R² {F['R2'] - B['R2']:+.4f}. "
         "Duyurudaki ifadeyle performansın artması zorunlu değildir; nedenleri sonuç bölümünde açıklanmıştır."), 5.5, 16, RED if not better else GREY)

# --------------------------------------------------------------- 16. Ek deneyler
s = new_slide("Ek Deneyler: Yöntem Karşılaştırmaları", "Diğer tüm adımlar sabit; yalnızca ilgili yöntem değiştirildi")
picture(s, fig("30_yontem_karsilastirmalari"), 0.3, 1.45, 12.7, 5.3)
miss_g, norm_g = grp("Eksik değer"), grp("Normalizasyon")
note(s, f"Eksik değerde satır silmek eğitim verisini yarıya indirdi (RMSE {f0(min(r['RMSE'] for r in miss_g if r['Deney']=='Satırı sil'))}); doldurma yöntemleri arasındaki fark küçük. "
        f"Normalizasyon yöntemleri arasında RMSE farkı yalnızca {f0(max(r['RMSE'] for r in norm_g) - min(r['RMSE'] for r in norm_g))} (ölçek duyarsız model).", 6.6, 13)

s = new_slide("Ek Deneyler: Sonuç Tablosu")
rows = [[r["Yöntem grubu"], r["Deney"], f0(r["MAE"]), f0(r["RMSE"]), f3(r["R2"]), f0(r["Eğitim kaydı"]), r["Özellik sayısı"]] for r in extra]
half = (len(rows) + 1) // 2
table(s, ["Grup", "Yöntem", "MAE", "RMSE", "R²", "Eğitim", "Öz."], rows[:half], 0.2, 1.1, 6.5, 6.0, 8, [1.1, 2.1, 0.7, 0.7, 0.5, 0.6, 0.4])
table(s, ["Grup", "Yöntem", "MAE", "RMSE", "R²", "Eğitim", "Öz."], rows[half:], 6.8, 1.1, 6.3, 6.0, 8, [1.1, 2.1, 0.7, 0.7, 0.5, 0.6, 0.4])

# --------------------------------------------------------------- 17. Veri kalitesi
s = new_slide("Veri Kalitesinin Karşılaştırılması")
q = R["quality"]
table(s, ["Veri seti özelliği", "Önce", "Sonra", "Hangi yöntem?"],
      [[r["Veri seti özelliği"], f0(r["Ön işleme öncesi"]) if r["Ön işleme öncesi"] == int(r["Ön işleme öncesi"]) else r["Ön işleme öncesi"],
        f0(r["Ön işleme sonrası"]) if r["Ön işleme sonrası"] == int(r["Ön işleme sonrası"]) else r["Ön işleme sonrası"], r["Hangi yöntem?"]] for r in q],
      0.5, 1.3, 12.3, 3.2, 11, [4.0, 1.1, 1.1, 6.1])
picture(s, fig("22_eksik_aykiri_once_sonra"), 0.5, 4.6, 6.2, 2.8)
picture(s, fig("21_boxplot_once_sonra"), 6.8, 4.6, 6.2, 2.8)

s = new_slide("Ön İşleme Öncesi ve Sonrası: Dağılımlar ve Korelasyon")
picture(s, fig("20_histogram_once_sonra"), 0.3, 1.2, 12.7, 3.0)
picture(s, fig("23_korelasyon_once_sonra"), 0.3, 4.2, 7.3, 3.2)
picture(s, fig("24_normalizasyon_once_sonra"), 7.7, 4.2, 5.4, 3.2)

s = new_slide("Özellik Seçimi, PCA ve Veri İndirgeme")
picture(s, fig("25_ozellik_secimi_pca"), 0.3, 1.2, 7.3, 3.4)
picture(s, fig("26_pca_once_sonra"), 7.7, 1.2, 5.4, 2.3)
sm = R["smoothing"]
cp = R["compression"]
bullets(s, [
    f"Özellik seçimi: {abl['4. + Normalizasyon (Z-Score)']['Özellik sayısı']} → {abl['5. + Özellik seçimi (MI) = Deney II']['Özellik sayısı']} özellik (indirgeme oranı %{(1 - abl['5. + Özellik seçimi (MI) = Deney II']['Özellik sayısı'] / abl['4. + Normalizasyon (Z-Score)']['Özellik sayısı']) * 100:.0f}).",
    "Örnekleme: eğitim kaydı %50/%25'e düşünce RMSE yükseldi (ek deney tablosu) → bilgi kaybı gözlendi.",
    "Distance düzleştirme (10 bin): ort. mutlak hata – " + ", ".join(f"{r['Yöntem']}: {r['Ortalama mutlak hata']:.2f}" for r in sm),
    "Sıkıştırma: gzip kayıpsız " + f"%{cp[1]['Oran'] * 100:.0f}" + " boyuta indirdi; kayıplı (float32 + 3 hane enlem/boylam) gzip ile %" + f"{cp[3]['Oran'] * 100:.0f}" + ".",
], top=4.65, height=2.8, size=13)

# --------------------------------------------------------------- Kod
s = new_slide("Kaynak Kodlarının Önemli Bölümleri (1/2)", "Aynı ayrım, aynı model: Deney I ve II'nin ortak çekirdeği")
code = '''idx_tr, idx_te = train_test_split(raw.index, test_size=0.2, random_state=42)

GB_PARAMS = dict(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

def evaluate(Xtr, ytr, Xte, yte, name):
    model = GradientBoostingRegressor(**GB_PARAMS)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    mse = mean_squared_error(yte, pred)
    return {"MAE": mean_absolute_error(yte, pred), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(yte, pred)}'''
tb = s.shapes.add_textbox(Inches(0.5), Inches(1.6), Inches(12.3), Inches(5.4))
tb.text_frame.word_wrap = True
p = tb.text_frame.paragraphs[0]
p.text = code
p.font.size, p.font.name = Pt(16), "Consolas"

s = new_slide("Kaynak Kodlarının Önemli Bölümleri (2/2)", "Veri sızıntısını önleyen kalıp: fit yalnızca eğitimde, transform her ikisinde")
code = '''# Eksik değer: medyanı SADECE eğitimden öğren
imp = SimpleImputer(strategy="median").fit(tr[miss_cols])
tr[miss_cols] = imp.transform(tr[miss_cols])
te[miss_cols] = imp.transform(te[miss_cols])

# Aykırı değer: 3xIQR sınırları eğitimden, ikisine de uygula
q1, q3 = tr[col].quantile([.25, .75]); iqr = q3 - q1
tr[col] = tr[col].clip(q1 - 3*iqr, q3 + 3*iqr)
te[col] = te[col].clip(q1 - 3*iqr, q3 + 3*iqr)

# Normalizasyon (Z-Score)
sc = StandardScaler().fit(Xtr[scale_cols])
Xtr[scale_cols] = sc.transform(Xtr[scale_cols])
Xte[scale_cols] = sc.transform(Xte[scale_cols])

# Özellik seçimi: MI'nin %95'ini taşıyan en küçük küme
mi = pd.Series(mutual_info_regression(sub, ysub), index=keep).sort_values(ascending=False)
k = int((mi.cumsum() / mi.sum() < 0.95).sum() + 1)'''
tb = s.shapes.add_textbox(Inches(0.5), Inches(1.5), Inches(12.3), Inches(5.6))
tb.text_frame.word_wrap = True
p = tb.text_frame.paragraphs[0]
p.text = code
p.font.size, p.font.name = Pt(14), "Consolas"

# --------------------------------------------------------------- Sonuç
s = new_slide("Sonuçlar ve Değerlendirmeler")
items = [f"Deney I → Deney II: RMSE {f0(B['RMSE'])} → {f0(F['RMSE'])} ({pct(B['RMSE'], F['RMSE']):+.1f}%), MAE {f0(B['MAE'])} → {f0(F['MAE'])} ({pct(B['MAE'], F['MAE']):+.1f}%), R² {f3(B['R2'])} → {f3(F['R2'])}."]
pca_r, sel_r = abl["6. + Boyut indirgeme (PCA, %95)"], abl["5. + Özellik seçimi (MI) = Deney II"]
if not better:
    items += [
        "Ön işleme performansı artırmadı; bunun olası nedenleri ek deneylerle desteklenmektedir:",
        (1, "Gradient Boosting ağaç tabanlıdır: ölçeklemeye duyarsız (normalizasyon yöntemleri arası RMSE farkı çok küçük) ve eşik bölünmeleriyle uç değerlere görece dayanıklıdır."),
        (1, "Baseline'da eksikler −1 ile doldurulduğundan ağaçlar 'eksik'liği ayrı bir bölge olarak öğrenebiliyor. Ölçüldü: aynı baseline'da −1 yerine medyan doldurunca RMSE 287.940 → 291.306 (+%1,2)."),
        (1, f"Özellik seçimi (RMSE {pct(abl['4. + Normalizasyon (Z-Score)']['RMSE'], sel_r['RMSE']):+.1f}%) ve özellikle PCA (RMSE {pct(sel_r['RMSE'], pca_r['RMSE']):+.1f}%) bilgi kaybına yol açtı."),
        (1, "Test seti ham dağılımı koruduğundan, eğitimden aykırı kayıt silmek ve ağır örnekleme faydasız/zararlı oldu."),
    ]
else:
    items += ["Ön işleme model hatasını azalttı; en büyük katkı ek deney tablosunda ayrıntılı gösterilmiştir."]
items += [
    "Veri kalitesi belirgin iyileşti: eksik hücre 13.256 → 0, geçersiz değer 18 → 0, uç aykırı değerler azaldı, veri boyutu küçüldü.",
    "Veri sızıntısı önlendi: tüm öğrenilen dönüşümler yalnızca eğitim verisinden fit edildi; test seti hiçbir deneyde değişmedi.",
    "Sınırlılık: tek rastgele ayrım ve varsayılan model parametreleri; çapraz doğrulama ve hiperparametre ayarı gelecek çalışma olabilir.",
]
bullets(s, items, size=15)

s = new_slide("Kaynakça")
bullets(s, [
    "Kaggle, Melbourne Housing Snapshot (dansbecker/melbourne-housing-snapshot): https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot",
    "Han, J., Kamber, M., Pei, J. (2011). Data Mining: Concepts and Techniques (3. baskı). Morgan Kaufmann.",
    "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.",
    "Pedregosa, F. ve ark. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.",
    "Veri Madenciliği ders notları ve proje duyurusu (Dr. Öğr. Üyesi Bahar Milani, 2026–2027 Güz).",
], size=16)
note(s, "Bireysel proje: tüm aşamalar tek öğrenci tarafından gerçekleştirilmiştir.", 5.5, 16)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
prs.save(args.out)
print("Sunum kaydedildi:", args.out, "| slayt sayısı:", len(prs.slides))
