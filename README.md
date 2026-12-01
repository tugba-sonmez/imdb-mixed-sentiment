# IMDb Mixed Sentiment

İngilizce film yorumlarını olumlu, olumsuz ve karma duygu olarak sınıflandıran bir Python portföy projesi. Bir yorum hem filmi över hem de bazı yönlerini eleştirirse, komut satırı aracı bu karara dayanak olan bölümleri ve model skorlarını gösterir.

## Yöntem

1. Önceden eğitilmiş DistilBERT modeli yorumu bir bütün olarak değerlendirir. Bu ikili tahmin, karşılaştırma için temel yöntemdir.
2. Aynı model, cümlelere ve `but` veya `yet` gibi karşıtlık bağlaçlarıyla ayrılan bölümlere uygulanır.
3. Skoru 0,85 veya üzerindeki bölümler kanıt olarak sayılır. Olumlu ve olumsuz kanıtların her biri toplam bölüm sayısının en az %35’ine ulaştığında sonuç `MIXED` olur. Diğer durumlarda yorumun tamamı için verilen ikili tahmin kullanılır. `--mixed-share 0.30` seçeneği daha fazla karma yorumu yakalamak için denenebilir.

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
.\.venv\Scripts\python.exe sentiment.py --imdb-sample --mixed-share 0.30
.\.venv\Scripts\python.exe sentiment.py --imdb-mixed
.\.venv\Scripts\python.exe sentiment.py --imdb-mixed --mixed-share 0.30
.\.venv\Scripts\python.exe sentiment.py --imdb-mixed-dev --mixed-share 0.30
.\.venv\Scripts\python.exe sentiment.py --mobo
.\.venv\Scripts\python.exe sentiment.py --mobo --mixed-share 0.30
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
| Bölüm bazlı, %35 eşik | 69/100 (%69) | 0,784 | 24 |
| Bölüm bazlı, %30 eşik | 59/100 (%59) | 0,728 | 38 |

İlk denemede her iki yönde birer güçlü bölüm yeterli sayılıyordu. Bu kural 90 yorumu karma işaretledi. Bölüm oranı eşiği bu bulgudan sonra eklendi ve aynı 100 yorumda karma tahminlerin sayısı 24’e indi. Bu sonuç bir geliştirme ölçümüdür. Doğal yorumlarda karma duygu başarısını ölçmek için gerçek karma etiketleri gerekir.

**Karma duygu içeren gerçek yorumlar.** IMDb’nin etiketsiz bölümünden 36 gerçek yorum seçildi. İlk grupta 16 karşıtlık bağlacı içeren ve 8 bu bağlaçları içermeyen kısa yorum var. Diğer 12 yorum, karşıtlık bağlacının çevresinde olumlu ve olumsuz sözcükler bulunan örneklerden seçildi. Sonuçları tekrar üretmek için [yorum kimlikleri ve referans etiketleri](examples/imdb_mixed_labels.csv) yeterli. Komut, yorumları Stanford arşivinden yerelde okur.

Referans etiketlerini bir dil modeli, sınıflandırıcının tahminlerini görmeden yorumları okuyarak atadı. Bir filme ilişkin belirgin bir övgü ve belirgin bir eleştiri aynı yorumda bulunuyorsa `MIXED` kullanıldı. İnsan doğrulaması yapılmadı. Küçük örneklem, karşıtlık içeren yorumlar ağırlıkta seçildiği için genel IMDb dağılımını temsil etmiyor.

| Yöntem | Doğruluk | Makro F1 | Karma precision | Karma recall | Karma F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yorumun tamamı | 28/36 (%77,8) | 0,571 | — | 0/7 (%0) | 0,000 |
| Bölüm bazlı, %35 eşik | 24/36 (%66,7) | 0,653 | 4/12 (%33,3) | 4/7 (%57,1) | 0,421 |
| Bölüm bazlı, %30 eşik | 26/36 (%72,2) | 0,724 | 7/16 (%43,8) | 7/7 (%100) | 0,609 |

Bölüm oranı ve model skoru eşiklerini, bağlaç şartını ve uzunluğa göre ağırlıklandırmayı önce [22 ayrı gerçek yorumda](examples/imdb_mixed_dev_labels.csv) karşılaştırdım. Bu sette karma F1 skoru 0,364’ten 0,500’e çıktı. Aynı dil modeli etiketleme yöntemiyle hazırlanan geliştirme setinden iki oyun yorumu değerlendirme öncesi çıkarıldı. %30 oranı ve 0,85 skoru bu geliştirme setinde seçildi. 36 yorumluk örnekte %30 eşik, üç ek karma yorumu yakaladı ve dokuz tek kutuplu yorumu karma işaretledi. 100 IMDb yorumunda %35 eşik daha fazla ikili etiketle eşleştiği için varsayılan olarak kullanılıyor.

### İnsan etiketli cümlelerden yorum düzeyi değerlendirme

MOBO v0.2 arşivindeki IMDb cümlelerini yorum kimliği ve cümle sırasına göre birleştirdim. Arşivdeki her cümlesi tek bir etiket değeri taşıyan ve en az bir olumlu veya olumsuz cümlesi olan yorumları kullandım. Olumlu ve olumsuz insan etiketlerinin ikisi de bulunan yorumlar `MIXED` sayıldı. Bu kuralla 59 olumlu, 8 olumsuz ve 26 karma olmak üzere 93 yorum elde edildi. Normalize edilmiş metinde önceki IMDb değerlendirmeleriyle tam eşleşme bulunmadı. Model ve eşikler bu ölçüm öncesinde sabitlendi. [MOBO v0.2 arşivi (CC BY 4.0)](https://zenodo.org/records/6348894) · [Etiketleme yöntemi](https://aclanthology.org/2021.naacl-main.228/)

| Yöntem | Doğruluk | Makro F1 | Karma precision | Karma recall | Karma F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yorumun tamamı | 62/93 (%66,7) | 0,441 | — | 0/26 (%0) | 0,000 |
| Bölüm bazlı, %35 eşik | 56/93 (%60,2) | 0,523 | 8/24 (%33,3) | 8/26 (%30,8) | 0,320 |
| Bölüm bazlı, %30 eşik | 57/93 (%61,3) | 0,580 | 14/36 (%38,9) | 14/26 (%53,8) | 0,452 |

%30 eşik, %35’e göre altı ek karma yorumu yakaladı ve toplamda bir ek doğru tahmin üretti. Tablodaki karma sınıfı, cümle etiketlerinden türetilmiş bir referans. İnsanların yorumu bir bütün olarak nasıl etiketleyeceğini ve IMDb genelindeki sınıf dağılımını ölçmek için ayrıca değerlendirme gerekir. Komut, arşivi ilk çalıştırmada Zenodo’dan indirir ve dosyanın sağlama toplamını kontrol eder.

## İyileştirme alanları

- Yorum düzeyinde bağımsız insan etiketleri toplayıp cümle etiketlerinden türetilen sonuçlarla anlaşmazlıkları incelemek.
- Eşik seçimini daha büyük bir doğrulama kümesinde tekrarlayıp sonucu insan etiketli, daha önce görülmemiş bir test kümesinde ölçmek.
- İroni, olumsuzlama ve çok uzun yorumlar için hata analizi yapmak. Model, her çağrıda metni 512 token ile sınırlar.
