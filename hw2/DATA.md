# Данные и запуск

Ганболд Гантулга

[Архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1) занимает 728 МиБ. С распакованными файлами потребуется около 1,5 ГиБ.

Из корня репозитория (Python 3.9–3.12):

```bash
cd hw2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
curl -fL --retry 3 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' -o data/zen_dataset.tar.gz
python -m jupyter lab experiments.ipynb
```

Выберите ядро созданного окружения и выполните все ячейки. Ноутбук сам извлечёт `user_ratings.gz` и `item_meta.gz`. Отбор подвыборки и её размеры приведены в [первом разделе ноутбука](experiments.ipynb).
