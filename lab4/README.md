# Лабораторная №4: диффузионный шумоподавитель речи

Условная **диффузионная модель (DDPM)**, которая очищает речь от аддитивного шума.
Модель работает по амплитудным спектрограммам: прямой процесс постепенно зашумляет
чистый спектр до гауссовского шума, обратный — восстанавливает его, принимая
грязный спектр как условие. Обучение — ε-параметризация с MSE-лоссом, сэмплинг —
полный DDPM или ускоренный DDIM.

## Что делает пайплайн (одна команда)

1. Скачивает датасет **Google Speech Commands** (через `torchaudio`, автоматически).
2. Синтезирует шумы (белый, розовый, сетевой гул, «гул толпы») и микширует их
   в чистую речь со случайным SNR ∈ [-5, 15] дБ.
3. Считает статистики нормализации спектрограмм.
4. Обучает условный U-Net предсказывать внесённый шум — или скачивает готовый
   чекпоинт по `CHECKPOINT_URL`.
5. Оценивает качество на валидации: **SNR** и **SI-SDR** до/после, по типам шума.
6. Собирает самодостаточный **`out/report.html`**: конфиг, EDA, кривая обучения,
   таблица метрик, примеры «до/после» со встроенными аудиоплеерами и
   визуализация диффузионного процесса по шагам.

## Быстрый старт: Docker (рекомендуется)

Образ по умолчанию собирается с **torch 1.13.1 + CUDA 11.6** — последняя связка,
совместимая с драйвером 512.78 (обновлять его не нужно). На машине без GPU те же
колёса работают в CPU-режиме. Команды ниже — в синтаксисе PowerShell (в bash
замените `${PWD}` на `$(pwd)`):

```powershell
docker build -t diffusion-denoiser .

# Сквозной тест на синтетике (~2 мин на CPU): проверяет, что пайплайн работает
docker run --rm -e SMOKE=1 -v ${PWD}/out:/app/out diffusion-denoiser

# Полный прогон на GPU: Windows + Docker Desktop (WSL2-бэкенд);
# драйвер 512.78 поддерживает GPU в контейнерах (нужно >= 510.06)
docker run --rm --gpus all -v ${PWD}/data:/app/data -v ${PWD}/out:/app/out diffusion-denoiser
```

Отчёт появится в `./out/report.html`, чекпоинт — в `./out/checkpoint.pt`
(при повторном запуске подхватится автоматически, обучение не повторится).

> Обучение на CPU возможно (модель ~12.5 млн параметров), но медленно. Для полного
> прогона нужен GPU (4–6 ГБ достаточно) или Colab. Если драйвер когда-нибудь
> обновится, можно пересобрать образ с современным torch:
> `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 --build-arg TORCH_VERSION="torch torchaudio"`.

## Локальный запуск (без Docker)

```powershell
py -3.10 -m venv .venv; .\.venv\Scripts\Activate.ps1
# torch 1.13.1 + cu116 — под драйвер 512.78; на новых драйверах можно свежий torch
pip install torch==1.13.1 torchaudio==0.13.1 --index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
python main.py --smoke                # тест
python main.py                        # полный прогон
```

## Скачивание готовой модели вместо обучения

После обучения залейте `out/checkpoint.pt` куда-нибудь с прямой ссылкой
(Hugging Face Hub, Google Drive с прямым доступом, S3) и запускайте:

```bash
docker run --rm -e CHECKPOINT_URL="https://.../checkpoint.pt" \
           -v $(pwd)/out:/app/out diffusion-denoiser
```

Модель, статистики нормализации и история обучения будут взяты из чекпоинта;
пайплайн сразу перейдёт к оценке и отчёту. Флаг `--force-train` — обучить заново.

## Обучение на своём датасете (студийные записи + Brouhaha)

Если вместо Speech Commands используется собственный корпус с покадровым анализом
Brouhaha (`фонограмма.wav` + `фонограмма_brouhaha.csv` в папках дикторов), данные
отбираются скриптом `src/selection.py`:

```bash
# Windows (cmd/PowerShell), в корне проекта:
python -m src.selection --dataset-root "D:\ITMO_NIR\dataset_ver1_20speakers\wav" ^
    --out-dir data_lists --val-speakers sp6 sp14
```

Скрипт сканирует папки дикторов, режет фонограммы на клипы по 1.016 с, по покадровым
`snr`/`is_vad` отбрасывает клипы ниже порогов (`--min-clip-snr 35`, `--min-clip-vad 0.85`)
и пишет `data_lists/train_clips.csv` + `data_lists/val_clips.csv`. Валидация —
speaker-disjoint (целые дикторы), потому что тест — на речи новых людей; состав
валидируемых меняется флагом `--val-speakers`. Для обучения денойзера важно, чтобы
эталон был чистым: шум мы добавляем сами, поэтому шумные файлы смело отбрасываем.

Если обучение будет в контейнере, где датасет смонтирован по другому пути, сразу
пишите манифесты с контейнерными путями:

```bash
python -m src.selection --dataset-root /home/user/dataset_ver1_20speakers/wav \
    --out-dir data_lists --path-prefix /data/wav
# -> пути в CSV будут /data/wav/sp6_.../sp6_2001.wav
```

Затем обучение:

```bash
python main.py --train-manifest data_lists/train_clips.csv \
               --val-manifest data_lists/val_clips.csv --batch-size 16
```

## Windows + GPU 6 ГБ: практические заметки

- **Драйвер 512.78 не обновляем** — поэтому образ собран на torch 1.13.1+cu116
  (последняя версия под CUDA 11.6). В коде есть fallback'и под 1.13
  (ручной attention вместо SDPA, torch.load без weights_only).
- **GPU в Docker**: Docker Desktop с WSL2-бэкендом; флаг `--gpus all`. Драйвер
  512.78 это поддерживает (нужно >= 510.06). Проверка: `docker run --rm --gpus all diffusion-denoiser python -c "import torch; print(torch.cuda.is_available())"`.
- **Память.** На 6 ГБ запускайте с `--batch-size 16 --grad-ckpt` (gradient
  checkpointing: активации пересчитываются на backward, памяти хватает с запасом,
  скорость ~-30%). Без `--grad-ckpt` берите `--batch-size 8`.
- **Пути.** В манифестах — контейнерные пути (см. `--path-prefix` у selection.py).
  Датасет монтируется в контейнер: `-v /mnt/d/ITMO_NIR/dataset_ver1_20speakers/wav:/data/wav:ro`.
- **Чтение wav.** Цепочка бэкендов: torchaudio (читает фрагменты) → soundfile
  (нестандартные wav: float64, extensible, mp3-in-wav) → scipy.

## Тест на афазийных фонограммах (inference)

Чистого эталона у тестовых записей нет — поэтому вместо SNR/SI-SDR сравниваем
показатели Brouhaha до и после денойза.

```powershell
# в контейнере (D:\ примонтирован как /mnt/d):
docker run --rm --gpus all -v D:\:/mnt/d -v ${PWD}/out:/app/out diffusion-denoiser `
    python -m src.inference --checkpoint out/checkpoint.pt `
        --input-dir /mnt/d/AML_labs/lab1-aphasia-fusion/data/raw `
        --out-dir /mnt/d/AML_labs/lab1-aphasia-fusion/data/denoised

# или локально:
python -m src.inference --checkpoint out\checkpoint.pt ^
    --input-dir "D:\AML_labs\lab1-aphasia-fusion\data\raw" ^
    --out-dir "D:\AML_labs\lab1-aphasia-fusion\data\denoised"
```

Скрипт обходит `aphasia/`, `nt/`, `nt_train/` рекурсивно, режет длинные записи на
перекрывающиеся окна (50% overlap, усреднение спектров — без щелчков на стыках),
пишет очищенные wav с сохранением структуры папок и `inference_report.html`
со спектрограммами и аудио «до/после». По умолчанию выход 16 кГц моно (это нормально
для Brouhaha — она сама ресэмплирует в 16k); флаг `--keep-sr` вернёт исходную
частоту дискретизации. Дальше прогоняете свой Brouhaha-анализ по очищенным файлам
и сравниваете snr / c50 / vad_speech_ratio с исходными.

## Полный workflow в Ubuntu (bash)

```bash
# 0. Сборка образа
docker build -t diffusion-denoiser .

# 1. Тест пайплайна (~2 мин на CPU)
docker run --rm -e SMOKE=1 -v $(pwd)/out:/app/out diffusion-denoiser

# 2. Отбор клипов (в контейнере; датасет смонтирован read-only)
docker run --rm \
    -v /mnt/d/ITMO_NIR/dataset_ver1_20speakers/wav:/data/wav:ro \
    -v $(pwd)/data_lists:/app/data_lists \
    diffusion-denoiser python -m src.selection \
        --dataset-root /data/wav --out-dir /app/data_lists \
        --val-speakers sp6 sp14 --path-prefix /data/wav

# 3. Обучение на GPU (для --gpus all нужен nvidia-container-toolkit)
docker run --rm --gpus all \
    -v $(pwd)/out:/app/out \
    -v $(pwd)/data_lists:/app/data_lists \
    -v /mnt/d/ITMO_NIR/dataset_ver1_20speakers/wav:/data/wav:ro \
    diffusion-denoiser python main.py \
        --train-manifest data_lists/train_clips.csv \
        --val-manifest data_lists/val_clips.csv --batch-size 16 --grad-ckpt

# 4. Тест на афазийных фонограммах
docker run --rm --gpus all \
    -v $(pwd)/out:/app/out \
    -v /mnt/d/AML_labs/lab1-aphasia-fusion/data/raw:/data/raw:ro \
    diffusion-denoiser python -m src.inference \
        --checkpoint out/checkpoint.pt \
        --input-dir /data/raw \
        --out-dir out/denoised
```

## Удалённая Linux-машина (современный драйвер, GPU 12 ГБ)

Если драйвер новее (>= 525), собираем образ со свежим torch 2.2 + cu121
(быстрый SDPA-attention; cu121 — последняя ветка с поддержкой Maxwell/Pascal,
для GTX TITAN X новее брать нельзя):

```bash
docker build -t diffusion-denoiser \
    --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 \
    --build-arg TORCH_VERSION="torch==2.2.2 torchaudio==2.2.2" .
```

### Что куда копировать (scp/rsync с локальной машины)

```
~/lab4_diffusion-denoiser/              ← проект (этот zip распаковать)
~/lab4_diffusion-denoiser/data_lists/   ← train_clips.csv, val_clips.csv
                                          (можно скопировать готовые — пути внутри
                                          контейнерные /data/wav, они сработают и там)
~/data/dataset_ver1_20speakers/wav/     ← студийный датасет: папки sp1..sp20 (wav + csv)
~/data/aphasia_raw/                     ← тест: папки aphasia/, nt/, nt_train/
```

Пример заливки с локальной машины (из WSL):

```bash
scp -r /mnt/d/AML_labs/lab4_diffusion-denoiser user@host:~/
scp -r /mnt/d/ITMO_NIR/dataset_ver1_20speakers user@host:~/data/
scp -r /mnt/d/AML_labs/lab1-aphasia-fusion/data/raw user@host:~/data/aphasia_raw
```

### Обучение и тест на удалёнке

```bash
cd ~/lab4_diffusion-denoiser

# обучение (12 ГБ: --grad-ckpt не нужен, батч можно 24–32)
docker run --rm --gpus all \
    -v $(pwd)/out:/app/out \
    -v $(pwd)/data_lists:/app/data_lists \
    -v $HOME/data/dataset_ver1_20speakers/wav:/data/wav:ro \
    diffusion-denoiser python main.py \
        --train-manifest data_lists/train_clips.csv \
        --val-manifest data_lists/val_clips.csv \
        --batch-size 24 --num-workers 8

# тест на афазийных фонограммах
docker run --rm --gpus all \
    -v $(pwd)/out:/app/out \
    -v $HOME/data/aphasia_raw:/data/raw:ro \
    diffusion-denoiser python -m src.inference \
        --checkpoint out/checkpoint.pt \
        --input-dir /data/raw \
        --out-dir out/denoised
```

Обучение возобновляемо: чекпоинт пишется после каждой эпохи, повторный запуск
той же команды продолжит с места прерывания.

## Полезные флаги

| Флаг | Назначение |
|---|---|
| `--smoke` / `SMOKE=1` | синтетика + крошечная модель, проверка пайплайна за ~2 мин |
| `--epochs N` | переопределить число эпох |
| `--max-train-samples N` | ограничить обучающую выборку |
| `--sampler ddpm` | полный DDPM-сэмплинг вместо DDIM (медленнее) |
| `--checkpoint-url URL` | скачать чекпоинт вместо обучения |
| `--train-manifest / --val-manifest` | обучение на своих клипах (см. раздел выше) |
| `--grad-ckpt` | gradient checkpointing — экономия памяти GPU ценой ~30% скорости |
| `--force-train` | игнорировать найденный чекпоинт и обучить заново |

## Структура проекта

```
├── Dockerfile, docker-compose.yml, requirements.txt
├── main.py                 # точка входа: весь пайплайн
├── pyproject.toml          # конфиг mypy (проверка типов: mypy .)
└── src/
    ├── config.py           # типизированные dataclass-конфиги
    ├── audio.py            # STFT, компрессия спектра, восстановление волны
    ├── diffusion.py        # расписание шума, q_sample, сэмплеры DDPM/DDIM
    ├── model.py            # условный U-Net (ResBlocks + attention + time-embedding)
    ├── data.py             # Speech Commands / синтетика, генераторы шума, датасет
    ├── selection.py        # отбор train/val клипов из корпуса по Brouhaha-CSV
    ├── train.py            # цикл обучения
    ├── evaluate.py         # SNR, SI-SDR, сбор примеров
    ├── inference.py        # пакетный денойзинг папки (тест на афазии)
    └── report.py           # генерация HTML-отчёта (всё в base64)
```

## Ключевые решения (для защиты)

- **Представление**: амплитудный STFT-спектр 256×128 со степенной компрессией
  (`mag**0.3`) и нормализацией по статистикам train-подвыборки. Фаза при
  восстановлении берётся от зашумлённого сигнала — классический baseline;
  апгрейд — диффузия по комплексному спектру (real/imag).
- **Условная генерация**: грязный спектр конкатенируется с x_t по каналам —
  модель учится именно вычитать «правильный» шум.
- **DDIM**: 25 шагов вместо 200 при сопоставимом качестве — можно показать
  сравнением `--sampler ddpm` vs `--sampler ddim`.
- **Типизация**: весь код аннотирован, конфиг на dataclass'ах,
  `mypy .` проходит (конфиг в `pyproject.toml`).
- **Воспроизводимость**: фиксированные seed'ы; шум для примера `i` на эпохе `e`
  детерминирован парой `(i, e)`.

## Возможные расширения (если спросят «что дальше»)

1. Диффузия по комплексному спектру (предсказывать real/imag) — честное
   восстановление фазы, выше потолок качества.
2. Метрики PESQ/STOI (пакеты `pesq`, `pystoi`).
3. Classifier-free guidance по типу шума.
4. Сравнение с классическим спектральным вычитанием / Wiener-фильтром как baseline.
