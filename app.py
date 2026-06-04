import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import easyocr
import re
import difflib
from PIL import Image

# Sayfa Genişlik ve Başlık Ayarları
st.set_page_config(page_title="Gelişmiş Saat Analiz Sistemi", page_icon="⌚", layout="wide")
st.title("⌚ Yapay Zeka Destekli Saat Tanıma, OCR ve Bilgi Bankası Hattı")
st.write("Hocanın istediği iç içe geçmiş (Pipeline) görüntü işleme ve veri filtreleme mimarisi.")

# 1. BİLGİ BANKASI (VERİTABANI) ALGORİTMASI
# OCR'dan gelen markaya göre saatin özelliklerini getiren sözlük yapısı
BRAND_DATABASE = {
    "CASIO": {
        "Mensei": "Japonya 🇯🇵",
        "Kurulus": "1946",
        "Tip": "Dijital, Kuvars ve Darbeye Dayanıklı Yapı Öncelikli",
        "Detay": "Dünyanın ilk seri üretim dijital saat üreticilerinden biridir. Özellikle G-Shock serisiyle ekstrem sporlarda dayanıklılık standardını belirlemiştir. Dijital saat koleksiyonculuğunun ve retro kültürün temel taşıdır."
    },
    "SWATCH": {
        "Mensei": "İsviçre 🇨🇭",
        "Kurulus": "1983",
        "Tip": "Kuvars / Sanat, Moda ve Günlük Yaşam Tasarımları",
        "Detay": "1980'lerdeki büyük İsviçre saat krizini plastik, renkli ve uygun fiyatlı tasarımlarıyla çözerek endüstriyi kurtaran devrimsel markadır. Sanatçılarla yaptığı ortaklıklar ve özel koleksiyon serileriyle bilinir."
    },
    "SEIKO": {
        "Mensei": "Japonya 🇯🇵",
        "Kurulus": "1881",
        "Tip": "Kuvars Mekanizma Mucidi / Otomatik ve Kinetik İşçilik",
        "Detay": "1969 yılında dünyanın ilk kuvars (pilli) saati olan Astron'u üreterek saatçilik tarihini kökten değiştirmiştir. Mekanik kalitesi ve dalgıç (diver) saatlerindeki başarısıyla hem giriş hem lüks segmentte saygı görür."
    }
}

# 2. MODELLERİ ÖNBELLEĞE ALARAK YÜKLEME
@st.cache_resource
def load_models():
    # Model klasörünü runs içindeki güncel train klasörüne göre güncelleyebilirsin (örn: train-2)
    yolo_model = YOLO("runs/detect/train/weights/best.pt")
    ocr_reader = easyocr.Reader(['en'], gpu=False) # Saat markaları genelde İngilizce karakterlidir
    return yolo_model, ocr_reader

model, reader = load_models()

# 3. METİN TEMİZLEME VE FİLTRELEME ALGORİTMASI
def filter_text(text):
    # Sadece harf ve rakamları tut, sembolleri temizle ve büyüterek eşleştirme kolaylığı sağla
    cleaned = re.sub(r'[^A-Za-z0-9]+', '', text)
    return cleaned.strip().upper()

def search_in_database(text):
    # 1. Önce tam eşleşme ara (Örn: metin "SEIKO123" ise direkt bulur)
    for brand in BRAND_DATABASE.keys():
        if brand in text:
            return brand
            
    # 2. Eğer tam eşleşme yoksa, Hata Toleransı (Fuzzy Matching) devreye girer
    # OCR "SEIKO" yerine "SELO" okursa %55 (0.55) benzerlik oranına bakarak hatayı kendi düzeltir.
    brands = list(BRAND_DATABASE.keys())
    matches = difflib.get_close_matches(text, brands, n=1, cutoff=0.55) 
    
    if matches:
        return matches[0]
        
    return None
# 4. YAN MENÜ (SIDEBAR) MOD SEÇİMİ
mod = st.sidebar.radio("Sistem Çalışma Modunu Seçin:", [
    "Yüksek Çözünürlüklü Fotoğraf Yükle (Detaylı Analiz)", 
    "Canlı Kamera (Real-Time Tarama)"
])

# ==================== MOD 1: FOTOĞRAF YÜKLEME VE DERİNDEN ANALİZ ====================
if mod == "Yüksek Çözünürlüklü Fotoğraf Yükle (Detaylı Analiz)":
    st.subheader("📸 Fotoğraf Analiz ve Bilgi Bankası Hattı")
    st.write("Kameradaki odaklanma sorununu aşmak ve hocaya veritabanı kurgusunu göstermek için en ideal moddur.")
    
    uploaded_file = st.file_uploader("Bir saat fotoğrafı seçin...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        img_cv2 = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Yüklenen Ham Görsel", use_container_width=True)
            
        if st.button("Görseli ve Kadranı Derinlemesine Analiz Et"):
            with st.spinner("İç içe algoritmalar zinciri (Pipeline) çalışıyor..."):
                
                # Algoritma 1: YOLO Nesne Tespiti
                results = model.predict(img_cv2, conf=0.4)
                boxes = results[0].boxes
                
                res_plotted = results[0].plot()
                res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                
                with col2:
                    st.image(res_rgb, caption="YOLO Modelinin Tespit Sonucu", use_container_width=True)
                
                if len(boxes) > 0:
                    st.success(f"Sistem Görselde {len(boxes)} Adet Saat Tespit Etti!")
                    
                    for idx, box in enumerate(boxes):
                        st.write(f"---")
                        st.write(f"### ⌚ {idx+1}. Saat Bölgesinin İç İçe Analiz Aşamaları:")
                        
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        
                        # Algoritma 2: CAPTURE (Saati Ana Görselden Kırpma)
                        cropped_watch = img_cv2[y1:y2, x1:x2]
                        
                        if cropped_watch.size != 0:
                            # Algoritma 3: ÖN İŞLEME (OCR için Görseli Çözünürlük Artırarak İyileştirme)
                            # Kırpılan alanı 2 kat büyütüyoruz ve gri tonlamaya çeviriyoruz (Görüntü İşleme)
                            resized_crop = cv2.resize(cropped_watch, (0,0), fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                            gray_crop = cv2.cvtColor(resized_crop, cv2.COLOR_BGR2GRAY)
                            
                            # Algoritma 4: İKİNCİL ANALİZ (Sadece Kırpılan Alana OCR Gömme)
                            ocr_results = reader.readtext(gray_crop)
                            
                            detected_brand = None
                            st.write("**Kadran Üzerinde Tespit Edilen Yazı Parçaları:**")
                            
                            for (bbox, text, prob) in ocr_results:
                                filtered = filter_text(text)
                                if len(filtered) > 0:
                                    st.caption(f"• Okunan: `{text}` | Filtrelenmiş: `{filtered}` | Güven: %{prob*100:.1f}")
                                    
                                    # Filtrelenen metni veritabanında ara
                                    match = search_in_database(filtered)
                                    if match:
                                        detected_brand = match
                            
                            # Algoritma 5: BİLGİ BANKASI VE FİLTRELEME SONUCU
                            if detected_brand:
                                st.markdown(f"#### 🎯 Veritabanı Eşleşmesi Başarılı: **{detected_brand}**")
                                info = BRAND_DATABASE[detected_brand]
                                
                                # Bilgileri hocaya şık göstermek için kutu içine alıyoruz
                                st.info(f"""
                                **🌍 Üretim Yeri / Menşei:** {info['Mensei']}  
                                **📅 Kuruluş Tarihi:** {info['Kurulus']}  
                                **🔬 Mekanizma Karakteristiği:** {info['Tip']}  
                                **📖 Marka Ansiklopedik Bilgisi:** {info['Detay']}
                                """)
                            else:
                                st.warning("Kadran üzerindeki yazılar analiz edildi ancak sistem bilgi bankasındaki markalarla tam eşleşme sağlayamadı.")
                else:
                    st.error("YOLO modeli bu fotoğrafta net bir saat yapısı algılayamadı.")

# ==================== MOD 2: CANLI KAMERA (REAL-TIME) ====================
elif mod == "Canlı Kamera (Real-Time Tarama)":
    st.subheader("🎥 Real-Time Kamera Akışı")
    st.write("Kamerayı sol menüden açıp kapatabilirsiniz. Anlık nesne tespiti çalışır.")
    
    run_camera = st.sidebar.checkbox('Kamerayı Başlat')
    FRAME_WINDOW = st.image([])
    
    if run_camera:
        cap = cv2.VideoCapture(0)
        while run_camera:
            ret, frame = cap.read()
            if not ret:
                st.error("Kamera akışı kesildi.")
                break
            
            # Anlık YOLO tespiti
            results = model.predict(frame, conf=0.5, verbose=False)
            boxes = results[0].boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                # Ekrana yeşil kutu çiz
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, "Saat Algilandi", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Canlı kamerada da hafif bir OCR denemesi yapıp ekrana basmak için:
                cropped = frame[y1:y2, x1:x2]
                if cropped.size != 0:
                    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
                    ocr_res = reader.readtext(gray)
                    for (bbox, text, prob) in ocr_res:
                        filt = filter_text(text)
                        match = search_in_database(filt)
                        if match:
                            # Eğer canlı yayında markayı yakalarsa kutunun üstüne sarı yazıyla basar
                            cv2.putText(frame, f"MARKA: {match}", (x1, y2 + 25), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(frame_rgb)
        cap.release()
    else:
        st.info("Kamera kapalı. Canlı yayını başlatmak için sol taraftaki kutucuğu işaretleyin.")