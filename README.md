AegisSense Media AI 📺🧠🎙️Haber Etki & Yapay Zeka Duygu Analizi StüdyosuAegisSense Media AI, kullanıcıların canlı haber akışını izlerken verdikleri yüz mimiklerini ve mikrofon ses/konuşma verilerini gerçek zamanlı olarak analiz eden, haberin izleyici üzerindeki stres ve duygu etkisini görselleştiren ve sesli asistan aracılığıyla kişiselleştirilmiş geri bildirim sunan yapay zeka destekli bir web uygulamasıdır.
✨ Temel ÖzelliklerCanlı Haber Yayını Simülasyonu: Farklı gerilim/duygu yüklerine sahip haber bültenleri, otomatik haber geçişi (22 sn) ve pozitif habere geçiş ("Akışı Yumuşat") desteği.
Kamera + Mikrofon Duygu Analizi:Tarayıcı üzerinden canlı kamera görüntüsü ile yüz bölgesi tespiti ve 48×48 gri tonlamalı CNN modeliyle 6 temel duygu tahmini (Kaygı, Öfke, Üzüntü, Şaşkınlık, Mutlu, Nötr).Web Audio API ile canlı ses enerjisi ölçümü.Web Speech API (STT) ile konuşulan kelimelerin anlık metne dönüştürülmesi ve kelime bazlı ruh hali çıkarımı.
Gerçek Zamanlı Etki Grafiği & Raporlama:Haber süresince mutluluk, stres ve haber yükü değişimini gösteren canlı Canvas grafiği.Dakika başı ortalama mutluluk/stres oranları ve haber bazlı duygu dağılımı özeti.
Sesli Haber Asistanı (TTS):Her haberin başında haber başlığını sesli sunar.Haber sonunda toplanan duygu ve konuşma analizlerini tek seferde özetleyerek izleyiciye sakinleştirici veya destekleyici tavsiyelerde bulunur.
30 saniyelik nefes molası ve akışı yumuşatma müdahaleleri içerir.Kişisel Kalibrasyon API'si: Kullanıcının kendi kamera kareleriyle modeli yeniden eğitip kişiselleştirmesine olanak tanıyan backend uç noktaları.
🛠️ Teknoloji YığınıBackend: Python, FlaskYapay Zeka / Derin Öğrenme: TensorFlow / Keras (CNN), NumPy, Pillow, Scikit-learnFrontend: HTML5, Tailwind CSS (CDN), Vanilla JavaScript,
HTML5 CanvasTarayıcı API'leri: MediaDevices (getUserMedia), Web Audio API, Web Speech API (SpeechRecognition & SpeechSynthesis), FaceDetector API📁 Proje Yapısı.
├── app.py                  # Flask sunucusu ve tahmin/kalibrasyon API uç noktaları
├── train_model.py          # CNN model mimarisi, veri üretimi, eğitim ve metrik kaydı
├── templates/
│   └── index.html          # AegisSense birleşik ekran arayüzü (index.html buraya konulmalıdır)
└── models/                 # İlk çalıştırmada otomatik oluşturulur
    ├── emotion_cnn.keras   # Eğitilmiş Keras CNN modeli
    └── metrics.json        # Test doğruluğu ve F1 skorları
Not: Flask'ın render_template("index.html") fonksiyonunun çalışabilmesi için index.html dosyasının templates/ klasörü içinde yer alması gerekir.
🚀 Kurulum ve Çalıştırma1. Gereksinimleri YükleyinPython 3.10+ sürümünün kurulu olduğundan emin olun. Sanal ortam oluşturup gerekli kütüphaneleri yükleyin:python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install flask tensorflow numpy pillow scikit-learn
2. Modeli Eğitin (İsteğe Bağlı)Uygulama ilk kez çalıştırıldığında models/emotion_cnn.keras dosyası yoksa model otomatik olarak eğitilir.
Dilerseniz önceden manuel olarak da eğitebilirsiniz:python train_model.py
3. Uygulamayı Başlatınpython app.py
Sunucu başladıktan sonra tarayıcınızdan (kamera ve mikrofon erişimi için Chrome veya Edge önerilir) şu adrese gidin:http://127.0.0.1:5000
🔌 API Uç NoktalarıMetodUç NoktaAçıklamaGET/Ana arayüzü (index.html) sunar.GET/api/metricsEğitilmiş modelin doğruluk, Macro F1 skorlarını ve özel kalibrasyon örnek sayılarını döner.
POST/api/predict_emotionBase64 kamera görüntüsü veya simülasyon duygusu alarak 6 duygu olasılığını ve haber stres endeksini hesaplar.POST/api/calibrateBelirli bir duygu etiketi için kullanıcıdan alınan kamera karelerini kaydeder ve yeterli örnek biriktiğinde modeli günceller.
POST/api/reset_calibrationKişisel kalibrasyon verilerini temizler ve modeli varsayılan haline döndürür.
⚠️ Bilinen NotlarTarayıcı İzinleri: Kamera ve mikrofon özelliklerinin çalışması için uygulamanın http://127.0.0.1:5000 veya localhost üzerinden açılması ve tarayıcı izinlerinin onaylanması gerekir.
Konuşma Tanıma (STT): Canlı konuşma metni özelliği tarayıcı tabanlı SpeechRecognition API'sini kullanır; en iyi deneyim için Google Chrome veya Microsoft Edge kullanmanız önerilir.
Kalibrasyon Dizini: app.py içerisinde kullanılan CUSTOM_DIR değişkeninin train_model.py içinde tanımlı olduğundan (ör. CUSTOM_DIR = BASE_DIR / "custom_data") emin olun.
📄 LisansBu proje eğitim, prototipleme ve araştırma amaçlı geliştirilmiştir.

GRUP ÜYELERİ
Azra KAÇAR
Rabia SİNDİRİR
Eda Nur İNAN
