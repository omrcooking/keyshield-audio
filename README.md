# KeyShield Audio

Yapay zeka modellerinin klavye tuş seslerinden (akustik yan kanal saldırıları / *acoustic side-channel attacks*) şifre veya metin tahmin etmesini zorlaştıran, **sıfır bağımlılıklı** (yalnızca Python 3 standart kütüphanesi kullanan) gerçek zamanlı akustik maskeleme aracı.

## Nasıl Çalışır?

1. **Tekrar Etmeyen Pembe Gürültü Tabanı (`520–8200 Hz`)**: Tuş vuruşlarının yoğunlaştığı frekans bandında gürültü tabanını yükseltir. Yavaş genlik modülasyonu ve kriptografik rastgelelik (`secrets.SystemRandom`) kullandığı için sabit döngü çıkarma (*template subtraction*) saldırılarına karşı dayanıklıdır.
2. **Prosedürel Sahte Tuş Sesleri**: Gerçek klavye seslerine benzeyen basma (*press*) ve bırakma (*release*) darbelerini rastgele zamanlama, perde ve stereo konumlandırmayla üretir. Mel-spektrogram sınıflandırıcıları ve tuşlar arası zamanlama (*inter-keystroke timing*) analizini yanıltır.
3. **Sıfır Keylogger Riski**: Gerçek klavye girişlerinizi **kesinlikle okumaz, kancalamaz veya kaydetmez.**
4. **Çift Tamponlu (Double-Buffered) Canlı Çalma**: Her ses bloğu çalınırken bir sonraki benzersiz blok arka planda hazırlanır.

## Dosyalar

- `keyshield.py` — Ana komut satırı arayüzü (CLI)
- `synth.py` — Saf Python pembe gürültü ve sahte klavye sesi sentezleyicisi
- `player.py` — Çapraz platform ses oynatıcı (`sounddevice`, `winsound`, `afplay`, `pw-play`, `paplay`, `aplay`, `ffplay`, `play`)
- `analyze.py` — Goertzel tabanlı frekans bandı ve kırpılma (*clipping*) analizörü
- `test_keyshield.py` — Birim testleri

## Kullanım

```bash
# Varsayılan hibrit koruma (pembe gürültü + sahte tuş sesleri)
python3 keyshield.py

# Şifre girerken Enter ile açıp kapatma modu
python3 keyshield.py --interactive

# Yüksek yoğunluklu koruma, 15 saniye
python3 keyshield.py --intensity high --duration 15

# Sadece sahte laptop klavye sesleri (görüşme sırasında daha doğal)
python3 keyshield.py --mode decoy --profile laptop

# Sistemdeki kullanılabilir ses motorlarını listele
python3 keyshield.py --list-backends

# Hoparlörsüz ortamda WAV dosyası üretip frekans dağılımını analiz et
python3 keyshield.py --export mask.wav --duration 10 --intensity high --analyze
```

### Parametreler

| Seçenek | Değerler | Varsayılan | Açıklama |
|---|---|---|---|
| `--mode` | `hybrid`, `decoy`, `noise` | `hybrid` | Maskeleme stratejisi |
| `--profile` | `mixed`, `mechanical`, `laptop`, `membrane` | `mixed` | Sahte klavye ses karakteri |
| `--intensity` | `low`, `medium`, `high`, `paranoid` | `medium` | Gürültü ve sahte tık yoğunluğu |
| `--volume` | `0.0` – `1.0` | `0.70` | Çıkış ses seviyesi |
| `--duration` | saniye | süresiz | Çalışma süresi |
| `--interactive` | bayrak | kapalı | Enter ile anlık aç/kapat |
| `--export` | dosya yolu | — | WAV dosyası olarak kaydet |
| `--analyze` | bayrak | kapalı | Frekans bandı ve RMS raporu göster |

## Test

```bash
python3 -m unittest -v test_keyshield.py
```

## Ek Güvenlik Notları

Hiçbir akustik maskeleme tek başına %100 mutlak garanti vermez. En güçlü koruma için:
- Hassas şifreleri bir **parola yöneticisinden otomatik doldurun** (klavyede hiç yazmayın).
- Görüşmelerde (Zoom, Discord, Teams vb.) şifre yazarken **mikrofonu sessize alın**.
- Bu aracı **hoparlör** açıkken kullanın; yalnızca kulaklıkla çalınırsa ortam mikrofonunu korumaz.
