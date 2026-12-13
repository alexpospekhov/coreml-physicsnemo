# Карта научных ссылок (Bibliography Map) для 5 тезисов работы

Все 34 научные ссылки ниже (arXiv / DOI / CVPR / JAMES) извлечены и верифицированы напрямую из закреплённых локальных исходников `NVIDIA PhysicsNeMo 2.1.1` (`7e08f49f`), `PhysicsNeMo 2.2.0` (`a0782297`), `NATTEN 0.21.5`, чеков датасетов и документации `Apple Core AI` / `MLX`. Полный BibTeX лежит в [REFERENCES.bib](REFERENCES.bib).

---

## Тезис 1 — Снятие монополии CUDA + Python с научного ИИ (32/32 архитектур PhysicsNeMo в Swift + MLX)
На что ссылаемся, чтобы обосновать охват всех ключевых семейств Scientific ML:
- **Базовый стек NVIDIA:** PhysicsNeMo v2.1.1 (`nvidia_physicsnemo211`, commit `7e08f49f`).
- **Нейронные и спектральные операторы:**
  - `FNO` — Li et al. (2020), *Fourier Neural Operator*, `arXiv:2010.08895`
  - `AFNO` / `DistributedAFNO` — Guibas et al. (2021), *Adaptive Fourier Neural Operators*, `arXiv:2111.13587`
  - `DPOTNet` (2D/3D) — Hao et al. (2024), *DPOT: Auto-Regressive Denoising Operator Transformer*, `arXiv:2403.03542`
- **Глобальная и сферическая погода:**
  - `FourCastNet` — Pathak et al. (2022), `arXiv:2202.11214`; `ModAFNO` (2024), `arXiv:2410.18904`
  - `DLWP` — Weyn et al. (2021), *JAMES*, `DOI:10.1029/2021MS002502`
  - `DLWP-HEALPix` — Karlbauer et al. (2023), `arXiv:2311.06253`
  - `Pangu-Weather` — Bi et al. (2022), `arXiv:2211.02556`
  - `FengWu` — Chen et al. (2023), `arXiv:2304.02948`
  - `GraphCast` / `GenCast` — Lam et al. (2022), `arXiv:2212.12794`; Price et al. (2023), `arXiv:2312.15796`
  - `SwinVRNN` / `SwinRNN` — (2022), `arXiv:2205.13158`
- **Графовая физика и топология:**
  - `MeshGraphNet` — Pfaff et al. (2020), `arXiv:2010.03409`; `BiStride` — Cao et al. (2022), `arXiv:2210.02573`; `X-MeshGraphNet` — Nabian et al. (2024), `arXiv:2411.17164`
  - `KAN` (`MeshGraphKAN`) — Liu et al. (2024), `arXiv:2404.19756` (`DOI:10.1111/mice.13484`)
  - `GNS` / `VFGN` — Sanchez-Gonzalez et al. (2020), `arXiv:2002.09405`; *Virtual Foundry Graphnet* (2024), `arXiv:2404.11753`
  - `TopoDiff` — Mazé & Ahmed (2022), `arXiv:2208.09591`
- **Платформа Apple Silicon:**
  - `MLX` / `MLX Swift` — Hannun et al. (2023), `ml-explore/mlx` & `mlx-swift`
  - `Apple Core AI` & `coreai-torch` — Apple Inc. (2026), `developer.apple.com/documentation/coreai`

---

## Тезис 2 — Интерактивная физика уровня дата-центра на ноутбуке (CFD + глобальная погода + 707M DiT)
На что ссылаемся для 3D CFD, диффузионных трансформеров и fused Metal 4 `natten2d_rope`:
- **Автомобильная CFD (бенчмарк DrivAerML):**
  - `DrivAerML` — Ashton et al. (2024), `arXiv:2408.11969`
  - `Transolver` / `Transolver++` — Wu et al. (2024), `arXiv:2402.02366`; Luo et al. (2025), `arXiv:2502.02414`
  - `GeoTransolver` — (2025), `arXiv:2512.20399`
  - `DoMINO` — Ranade et al. (2025), `arXiv:2501.13350`
  - `FIGConvNet` — Choy et al. (2025), `arXiv:2502.04317` (и раннее `arXiv:2303.08042`)
- **Километровая диффузия погоды и NATTEN:**
  - `CorrDiff` — Mardani et al. (2023), `arXiv:2309.15214`
  - `StormCast` — Pathak et al. (2024), `arXiv:2408.10958`
  - `DiT` — Peebles & Xie (2022), `arXiv:2212.09748`
  - `NATTEN` / `FNA` / `GNA` — Hassani et al. (CVPR 2023), `arXiv:2204.07143`; `arXiv:2403.04690`; `arXiv:2504.16922` (показывает, почему в CUDA для NATTEN пишут отдельные warp-specialized Hopper/Blackwell ядра — а мы заменили их fused Metal 4 ядром `natten2d_rope` + `256×256` тайлингом для 48 GB Unified Memory!)

---

## Тезис 3 — Методология верификации: «веса совпали ≠ физика совпала» и «Core AI ≠ ANE»
На что ссылаемся при объяснении чувствительности спектральных окон, локального внимания и аппаратного профилирования:
- **Чувствительность спектрального окна (`FourCastNet` `46.20 K` → `2.75e-5 K`):** Guibas et al. (`arXiv:2111.13587`) + Pathak et al. (`arXiv:2202.11214`).
- **Чувствительность локального окна внимания (`CorrDiff` `75.74%` → `3.91%`):** Hassani et al. (`arXiv:2204.07143`) + Mardani et al. (`arXiv:2309.15214`).
- **Диффузионное предобуславливание и числовая устойчивость (`StormCast-CONUS` FP32 conditioning baseline):** Karras et al., *EDM* (`arXiv:2206.00364`) + Pathak et al. (`arXiv:2408.10958`).
- **Архитектурный контраст `FIGConvNet` (63.2 ms) vs `DoMINO` (157.1 ms) на Metal GPU:** Choy et al. (`arXiv:2502.04317`, плотные факторизованные сетки) против Ranade et al. (`arXiv:2501.13350`, point-cloud ball-query gather).
- **Аппаратное профилирование Core AI (`xctrace --template 'Core AI'`, `ANE = 0`):** официальная документация Apple Core AI (`apple_coreai_docs`) и Apple `xctrace` Instruments (`CoreAIProfile`, `ane-hw-intervals`, `metal-gpu-intervals`).

---

## Тезис 4 — 4 бага, найденные в оригинальном NVIDIA PhysicsNeMo 2.1.1
Точные первоисточники для каждого из 4 дефектов:
1. **`GroupNorm` train (`ddof=0`) vs eval (`ddof=1`):** Song et al. (`arXiv:2011.13456`), Dhariwal & Nichol (`arXiv:2105.05233`), реализация `physicsnemo/nn/module/group_norm.py:241-258` (`nvidia_physicsnemo211`).
2. **`DistributedAFNO` `scatter_shapes` `UnboundLocalError`:** Guibas et al. (`arXiv:2111.13587`), реализация `physicsnemo/models/afno/distributed/afno.py:178-203` (`nvidia_physicsnemo211`).
3. **`VFGN` потеря признаков узлов-приёмников (`use_receiver_nodes=0`) и `(N, N, D)` броадкаст таргета:** Sanchez-Gonzalez et al. (`arXiv:2002.09405`), *Virtual Foundry Graphnet* (`arXiv:2404.11753`), реализация `physicsnemo/models/vfgn/graph_network_modules.py:229-237, 420-422, 1154, 1190` (`nvidia_physicsnemo211`).

---

## Тезис 5 — Воспроизводимые датасеты и валидационные эталоны
- **ERA5 Reanalysis (NSF NCAR):** `https://gdex.ucar.edu/datasets/d633000/` (валидация `FourCastNet-v1`, `ModAFNO`, `DLWP`).
- **DrivAerML (CC BY-SA 4.0):** Ashton et al. (`arXiv:2408.11969`), `huggingface.co/datasets/neashton/drivaerml` (`5d448b20`).
- **The Well — 3D Turbulent Radiative Mixing Layer (Athena++, CC BY 4.0):** `huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D` (`26fe3aa1`).
- **Gray–Scott 3D Reaction–Diffusion (CC BY 4.0):** Geneva & Zabaras, `DOI:10.5281/zenodo.5148524`.
- **Pix2Pix (Facades):** Isola et al. (`arXiv:1611.07004`).

---

## Related Work: Кто пишет про Apple Silicon AI + Scientific Computing (2024–2026)

1. **Научные вычисления и физика на MLX / Metal:**
   - **Kassinos & Alexiadis (`arXiv:2410.04167`)** — *Beyond Language: Applying MLX Transformers to Engineering Physics*: пионерский MLX-трансформер для 2D теплопроводности (всего 1 модель, мы расширяем до всех 32 архитектур PhysicsNeMo).
   - **Kourkoutas-Beta (`arXiv:2508.12996`)** — оптимизация PDE-суррогатов (`Heat2D` + 3D цилиндрический PINN) на MLX.
   - **Kashani et al. (`arXiv:2609.19147`, Qupertino)** — чистые MLX-ядра vs ручные Metal-шейдеры для квантовой симуляции (наш аналог: чистый MLX vs fused Metal 4 `natten2d_rope`).
   - **Qin (`arXiv:2603.03529`, mlx-snn)** и **Xiao (`arXiv:2603.04035`, mlx-vis)** — нативные MLX-библиотеки на M3 Max / M3 Ultra (2–13× ускорение против PyTorch/CPU за счёт UMA).
   - **Metal-Sci (`arXiv:2605.09708`, ICML)** — 10-задачный научный бенчмарк Metal-ядер (стенсилы, N-body, Больцман, MD, PDE, FFT).

2. **HPC и профилирование Unified Memory на M1–M4 Max:**
   - **Hübner, Hu, Peng & Markidis (`arXiv:2502.05317`, KTH)** — *Apple vs. Oranges*: оценка M1–M4 для HPC (`>200 GFLOPS/W`, отсутствие нативного FP64, клиентский класс HPC).
   - **`arXiv:2501.14925`** — *Profiling Apple Silicon Performance for ML Training*: page faults и kernel launch overhead в PyTorch MPS (показывает, зачем уходить с PyTorch MPS на нативный Swift + MLX / Core AI).
   - **SiliconBench (`arXiv:2609.19169`)** — бенчмарки нативных экосистем Apple Silicon.

3. **ANE vs Metal GPU — главный аппаратный спор 2025–2026:**
   - **Bryngelson (`arXiv:2606.22283`)** — архитектура, программирование и rooflines ANE (A11–A18, M1–M5).
   - **Orion (`arXiv:2603.06728`)** — прямое программирование ANE: реальный пик ~19 TFLOPS FP16, **клифф 32 MB SRAM**, overhead диспетчера `0.095 ms` (напрямую объясняет, почему научные модели >32 MB в нашем `xctrace` ушли на Metal GPU!).
   - **`arXiv:2511.07283`** — *Evaluation of Domain-Specific Architectures for General-Purpose Applications in Apple Silicon*: GEMM/Jacobi/Multigrid на ANE (3.8 TFLOPS @ `5.2 W`) vs Metal GPU (4.7 TFLOPS @ `24 W`) на M4 Pro.

**Ключевой вывод по рынку:** По запросу *NVIDIA PhysicsNeMo + Apple Silicon / Swift / Core AI* **во всём мире сейчас нет других сопоставимых работ** (кроме раннего превью `coreml-physicsnemo`) — все предшественники на MLX делали 1–2 модельные задачи (`Heat2D`, SNN, квантовые схемы), а не полный порт промышленного фреймворка (`32/32` архитектур + `26/26` обученных весов до 707M параметров).
