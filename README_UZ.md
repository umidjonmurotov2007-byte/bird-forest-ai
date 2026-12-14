# Bird & Forest AI — tuzatilgan versiya

## Nimalar o‘zgardi?
- Oldingi 32×32 piksel/rang xususiyatlari o‘rniga 128×128 HOG shakl xususiyatlari va HSV rang gistogrammalari ishlatiladi.
- Linear SVM modeli ishlatiladi.
- Augmentation faqat `data/split/train` rasmlariga qo‘llanadi.
- Validation va test rasmlari o‘zgartirilmaydi.
- Saytdagi `app.py` va `train.py` bir xil xususiyat ajratish funksiyasidan foydalanadi.

## Dataset
`data/split/train`, `data/split/validation`, `data/split/test` ichida `bird` va `forest` papkalari bo‘lishi kerak.

## O‘qitish
```bash
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

## Tekshiruv natijasi
Mavjud 139 train, 31 validation va 30 test rasmlari bilan:
- Validation accuracy: 80.65% (25/31)
- Test accuracy: 90.00% (27/30)
- Train augmentation: 1,112 namuna

Test to‘plami kichik (30 rasm), shuning uchun 90% natija barcha yangi rasmlarda ham shu aniqlik bo‘lishini kafolatlamaydi.
