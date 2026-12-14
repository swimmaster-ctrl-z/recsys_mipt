# Данные и запуск

Ганболд Гантулга Б05-351

Используется датасет Дзена: [zen_dataset.tar.gz](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1) (~728 МБ в сжатом виде, после распаковки около 1.5 ГБ). Внутри архива лежат оценки пользователей `user_ratings.gz` и метаданные статей `item_meta.gz`.

Также при первом запуске ноутбука автоматически скачивается компактный русскоязычный текстовый энкодер `cointegrated/rubert-tiny2` (~118 МБ с Hugging Face).

## Подготовка и запуск

Из корня репозитория (Python 3.9–3.12):

```bash
cd hw2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data
curl -fL --retry 3 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' -o data/zen_dataset.tar.gz
jupyter lab experiments.ipynb
```

В Jupyter Lab выберите ядро созданного окружения и запустите ячейки сверху вниз. Ноутбук сам распакует `user_ratings.gz` и `item_meta.gz` из архива. Подробности отбора подвыборки, каталога и разбиений приведены в первых двух разделах [experiments.ipynb](experiments.ipynb).
