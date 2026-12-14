# Bird & Forest AI — onlayn sayt

## Muhim
Saytni internetga chiqarish uchun `model.joblib` fayli ham shu papkaga qo‘shilishi shart. `model.joblib` foydalanuvchining kompyuterida yaratilgan, shu sababli ushbu tayyor web shablon ZIP ichida model fayli bo‘lmaydi.

## Streamlit Community Cloud orqali bepul joylash
1. GitHub.com saytida hisobga kiring.
2. Yangi repository yarating, masalan `bird-forest-ai`.
3. Ushbu papkadagi `app.py`, `requirements.txt`, `README.md`, `metrics.json` va o‘zingizdagi `model.joblib` faylini repositoryga yuklang.
4. Streamlit Community Cloud saytiga kiring: https://share.streamlit.io/
5. GitHub bilan kiring va `Create app` ni bosing.
6. Repository, branch (`main`) va main file path (`app.py`) ni tanlang.
7. `Deploy` tugmasini bosing. Tayyor bo‘lgach, Streamlit sizga ulashish uchun ommaviy URL beradi.

## Lokal sinash
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Sayt `model.joblib` ichidagi `model` va `classes` qiymatlaridan foydalanadi. `metrics.json` ixtiyoriy, faqat test aniqligini ko‘rsatish uchun ishlatiladi.
