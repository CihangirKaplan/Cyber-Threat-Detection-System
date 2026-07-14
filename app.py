from flask import Flask, render_template, request
import joblib
import random
import pandas as pd

app = Flask(__name__)

# Önceden eğittiğimiz modeli ve test verilerini sisteme yüklüyoruz
model = joblib.load('yapay_zeka_modeli.pkl')
X_test = pd.read_pickle('test_verileri.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/tara', methods=['POST'])
def tara():
    # Test verisinden rastgele bir internet trafiği satırı çekiyoruz
    rastgele_index = random.randint(0, len(X_test) - 1)
    ag_paketi = X_test.iloc[[rastgele_index]]
    
    # Modeli çalıştırıp bu paketin saldırı olup olmadığını tahmin ediyoruz
    tahmin = model.predict(ag_paketi)[0]
    
    # Tahmin sonucuna göre arayüze gidecek mesajı ve rengi belirliyoruz
    if tahmin == 1:
        durum = "🚨 DİKKAT: SİBER SALDIRI (ANOMALİ) TESPİT EDİLDİ!"
        renk = "red"
    else:
        durum = "✅ AĞ TRAFİĞİ GÜVENLİ VE NORMAL."
        renk = "green"
        
    return render_template('index.html', durum=durum, renk=renk)

if __name__ == '__main__':
    app.run(debug=True)