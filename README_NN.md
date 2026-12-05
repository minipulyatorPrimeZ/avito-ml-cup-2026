# Нейросетевой ранкер (для GPU)

Файлы: `nn_rank.py` и `common.py` положить в одну папку. Нужен полный датасет (распакованный competition.zip).

## Установка (RTX 50xx: нужна сборка PyTorch с CUDA 12.8 или новее)

```powershell
python -m pip install numpy pyarrow
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Последняя команда должна напечатать `True` и название видеокарты.

## Перед долгими запусками
- В свойствах окна cmd отключить «Быстрое выделение» (QuickEdit): иначе клик в окно ставит скрипт на паузу. Лучше работать в Windows Terminal.
- Отключить сон компьютера: `powercfg /change standby-timeout-ac 0`
- Писать вывод в лог и следить из другого окна:
  `Get-Content nn.log -Wait -Tail 20`

## Запуск

```powershell
# 1) Быстрая проверка: 1/16 train (~200 тыс. лент). Смотрим скорость (it/s) и val NDCG.
python nn_rank.py train --data "D:\путь\к\competition" --out runs\nn_quick --train-every 16 --eval-every 500 > nn_quick.log 2>&1

# 2) Полный train (3,15 млн лент), 1 эпоха
python nn_rank.py train --data "D:\путь\к\competition" --out runs\nn_full > nn_full.log 2>&1
```

- Эмбеддинги train (10,4 ГБ) загружаются целиком в RAM. Если памяти не хватает: `--no-emb-ram`.
- Если не хватает видеопамяти: `--max-tokens 6000`.
- Лучший по val NDCG чекпойнт сохраняется в `runs\<имя>\model.pt`, в конце автоматически
  создаются `val_pred.parquet` и `submission.parquet` (проверен по sample_submission).
- Полезные параметры: `--d 192 --layers 3` (модель больше), `--loss both`, `--epochs 2`,
  `--lr 5e-4`, `--hmax 128` (быстрее), `--no-debias` (без поправки на позицию, для сравнения).

## Что отправлять
Лог (`nn_*.log`), а также `val_pred.parquet` и `submission.parquet` из папки запуска:
их смешиваем с бустингом через `04_blend.py`.
