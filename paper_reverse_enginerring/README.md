# Paper reverse engineering

This is python implementation of all experiments of article:

Ivashkin V., Chebotarev P. Do logarithmic proximity measures outperform plain ones in graph clustering?
//International Conference on Network Analysis. – Springer, Cham, 2016. – С. 87-105.

You can use this code as a tutorial to understand how to use the library

How to run:

```bash
git submodule update --init --recursive
cd paper_reverse_enginerring
mkdir -p results cache/generated_kkmeans cache/generated_kward cache/datasets_kkmeans cache/datasets_kward/temp cache/competitions_kkmeans
python3 part2.py  # or any other part
```

Every part keeps its calculations in `cache` and writes plots and tables to `results`.
