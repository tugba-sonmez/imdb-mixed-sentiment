# IMDb Mixed Sentiment

İngilizce film yorumlarını olumlu, olumsuz ve karma duygu olarak sınıflandıran bir Python portföy projesi. Bir yorum hem filmi över hem de bazı yönlerini eleştirirse, komut satırı aracı bu karara dayanak olan bölümleri ve model skorlarını gösterir.

## Yöntem

1. Önceden eğitilmiş DistilBERT modeli yorumu bir bütün olarak değerlendirir. Bu ikili tahmin, karşılaştırma için temel yöntemdir.
2. Aynı model, cümlelere ve `but` veya `yet` gibi karşıtlık bağlaçlarıyla ayrılan bölümlere uygulanır.
3. Skoru 0,85 veya üzerindeki bölümler kanıt olarak sayılır. Olumlu ve olumsuz kanıtların her biri toplam bölüm sayısının en az %35’ine ulaştığında sonuç `MIXED` olur. Diğer durumlarda yorumun tamamı için verilen ikili tahmin kullanılır.

Bu repodaki uygulama kodu, karma karar kuralını, bölüm bazında açıklanabilir çıktıyı ve değerlendirme aracını içerir. İkili tahmin için SST-2 üzerinde önceden ince ayar yapılmış bir modelin sabit sürümdeki quantized ONNX dönüşümü CPU’da çalışır. Model skoru, ölçülmüş bir güvenilirlik oranı olarak yorumlanmamalıdır. [DistilBERT model kartı](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) · [ONNX ağırlıkları](https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english)

## Yerelde çalıştırma

Python 3.13 ile doğrulandı. PowerShell’de repo kökünden çalıştırın.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe sentiment.py --text "I loved the music but hated the ending."
```

İlk çağrıda model dosyaları Hugging Face’ten indirilir. Bu örnekte sonuç `MIXED` olur. Çıktı, müzik hakkındaki olumlu bölümü ve sonla ilgili olumsuz bölümü ayrı ayrı gösterir.

Değerlendirmeleri çalıştırmak için aşağıdaki komutları kullanın. IMDb ölçümünün ilk çalıştırması Stanford’dan veri setini indirir.

```powershell
.\.venv\Scripts\python.exe sentiment.py --evaluate examples/reviews.csv
.\.venv\Scripts\python.exe sentiment.py --imdb-sample
.\.venv\Scripts\python.exe sentiment.py --imdb-mixed
```

Komutlar doğruluk, makro F1, sınıf başına precision, recall ve F1 ile karışıklık matrisini JSON olarak döndürür.

## Değerlendirme

**Sentetik örnekler.** Her sınıftan altı örnek içeren [18 elle etiketli yorum](examples/reviews.csv), karma kurallarının davranışını göstermek için yazıldı.

| Yöntem | Doğruluk | Makro F1 | Doğru karma tahmini |
| --- | ---: | ---: | ---: |
| Yorumun tamamı | 12/18 (%66,7) | 0,533 | 0/6 |
| Bölüm bazlı | 18/18 (%100) | 1,000 | 6/6 |

Küçük ve sentetik örneklerdeki sonuç, doğal yorumlarda üç sınıflı başarıyı ölçmez.

**IMDb test örneği.** Stanford’un test bölümünden sabit tohumla (`42`) 50 olumlu ve 50 olumsuz yorum seçilir. IMDb gerçek etiketleri ikilidir. Bu karşılaştırmada `MIXED` tahmini gerçek etiketle eşleşmeyen sonuç olarak sayılır. Makro F1, gerçek etiketi bulunan iki sınıf üzerinden hesaplanır. [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)

| Yöntem | İkili etiketlerle eşleşme | Makro F1 | `MIXED` tahmini |
| --- | ---: | ---: | ---: |
| Yorumun tamamı | 88/100 (%88) | 0,880 | 0 |
| Bölüm bazlı | 69/100 (%69) | 0,784 | 24 |

İlk denemede her iki yönde birer güçlü bölüm yeterli sayılıyordu. Bu kural 90 yorumu karma işaretledi. Bölüm oranı eşiği bu bulgudan sonra eklendi ve aynı 100 yorumda karma tahminlerin sayısı 24’e indi. Bu sonuç bir geliştirme ölçümüdür. Doğal yorumlarda karma duygu başarısını ölçmek için gerçek karma etiketleri gerekir.

**Karma duygu içeren gerçek yorumlar.** IMDb’nin etiketsiz bölümünden 36 gerçek yorum seçildi. İlk grupta 16 karşıtlık bağlacı içeren ve 8 bu bağlaçları içermeyen kısa yorum var. Diğer 12 yorum, karşıtlık bağlacının çevresinde olumlu ve olumsuz sözcükler bulunan örneklerden seçildi. Sonuçları tekrar üretmek için [yorum kimlikleri ve referans etiketleri](examples/imdb_mixed_labels.csv) yeterli. Komut, yorumları Stanford arşivinden yerelde okur.

Referans etiketlerini bir dil modeli, sınıflandırıcının tahminlerini görmeden yorumları okuyarak atadı. Bir filme ilişkin belirgin bir övgü ve belirgin bir eleştiri aynı yorumda bulunuyorsa `MIXED` kullanıldı. İnsan doğrulaması yapılmadı. Küçük örneklem, karşıtlık içeren yorumlar ağırlıkta seçildiği için genel IMDb dağılımını temsil etmiyor. Ölçümde mevcut eşikler kullanıldı.

| Yöntem | Doğruluk | Makro F1 | Karma precision | Karma recall | Karma F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yorumun tamamı | 28/36 (%77,8) | 0,571 | — | 0/7 (%0) | 0,000 |
| Bölüm bazlı | 24/36 (%66,7) | 0,653 | 4/12 (%33,3) | 4/7 (%57,1) | 0,421 |

Bölüm bazlı kural, referans etiketlere göre dört karma yorumu buldu. Sekiz olumlu veya olumsuz yorumu karma saydı, üç karma yorumu da kaçırdı.

## İyileştirme alanları

- Karma etiketleri birden fazla insan değerlendiriciyle doğrulayıp anlaşmazlıkları incelemek.
- Model skoru eşiğini ve bölüm oranını ayrı bir doğrulama kümesinde seçip bağımsız bir test kümesinde son ölçümü yapmak.
- İroni, olumsuzlama ve çok uzun yorumlar için hata analizi yapmak. Model, her çağrıda metni 512 token ile sınırlar.
