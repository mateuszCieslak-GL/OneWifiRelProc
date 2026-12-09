# HANDOVER: lokalny worker LLM do logów RDK (stan na 2026-12-09)

Notatka przekazania między sesjami. Nie jest częścią OneWifi; leży na gałęzi `ccr-5e7b5e88-6qogij`
razem ze skryptem `rdk_log_tokens.py`. Można ją usunąć, gdy nie będzie potrzebna.

## Cel

- Lokalny **worker** (kandydat: Inkling-2-Mini, 26B MoE z pętlą) czyta logi RDK-B i wskazuje
  20–100 istotnych linii **planerowi** (większy model, eksperymenty; plan zapasowy: Qwen-3.8-Flash-Next
  120B-A6B w Q6+, na CPU + karty).
- Kilka–kilkanaście przebiegów na incydent; 1–kilkanaście paczek logów (szukanie początku problemu),
  potem porównanie z reprodukcją. **Prefill ważniejszy niż decode.**
- Worker ma zwracać **numery linii**, nie treść (oszczędza decode).

## Dane (jedna prawdziwa paczka, 112 plików, 90,6K linii, 10,4 MB)

- Surowo **4,1M tokenów** (tokenizer Inkling, 2,54 B/token). Ok. 95% to spam (pętle PAM, rbus).
- Digest v1: **157,5K** (3,8%). Największe: `ovsMeshDebugLogs` 50K, `SelfHeal` 35K (47% zachowane),
  `telemetry2_0` 20K.
- Digest v2 (JSON-y na bok, różnice zrzutów ovsdb, oś czasu): na 4 najcięższych plikach 71K → 8,8K
  (`ovsMesh` 50K → 2,1K, `telemetry` 20K → 6K). **Pełnej paczki na v2 jeszcze nie uruchomiono**
  (szacunek 90–100K).

## Skrypt `rdk_log_tokens.py` (w tym katalogu)

```sh
pip3 install --target "$HOME/pylibs/rdk" --no-deps tokenizers   # Ubuntu 23.04+ bez venv
export PYTHONPATH="$HOME/pylibs/rdk"
python3 rdk_log_tokens.py --download paczka.tgz                  # tylko statystyki (pierwszy raz: --download)
python3 rdk_log_tokens.py paczka.tgz --digest out/ --no-stats    # digesty + index/templates/json/snapshots/timeline
```

- Wyjście `out/`: `NNN_<plik>.digest.txt`, `index.txt` (legenda formatu), `templates.tsv` (stałe ID
  szablonów = hash, do porównań paczek), `json_dump.tsv`, `snapshots/` (pełny stan ovsdb: pierwszy
  i ostatni), `timeline.txt` (wspólna oś czasu `HH:MM:SS [NNN:linia] tekst`, bloki nawigacji).
- Reguły: szablon ≥ `--spam-count 200` linii w pliku → wycięty (lista w nagłówku + marker);
  `--max-variants 20`; `--max-line-chars 300`; JSON ≥ `--json-min-chars 200` → `json_dump.tsv`
  (hash z treści); UUID → 8 hex, spacje zwinięte; `--keep/--drop` (regexy, też z pliku);
  `--timeline-exclude`.
- Testowane tylko na danych syntetycznych i 4 przesłanych plikach (telemetry2_0, wifiBus,
  PAMlog.txt.1, ovsMeshDebugLogs).

## Sprzęt: ustalenia

- **Budżet:** jedna karta teraz (sufit ok. ceny V100/MI100), druga za kilka miesięcy. Ceny od
  użytkownika (PLN): MI100 i V100 ~5500, RTX 3090 ~6000, Quadro RTX 6000 5200–5700, A10 ~12K,
  RTX A4000 3500–4500, A4500 9–12K, RTX 4000 SFF Ada 7–8K, MI210 18–24K + VAT, MI50 32GB o połowę taniej.
- **Platforma:** EPYC 7532, PCIe 4.0, RAM już kupiony; płyta i CPU za ok. 2 miesiące. Plan: 3–4 GPU,
  sloty ograniczone (karty 3-slotowe trudne). Jest RTX 3080 Ti (12 GB); rozważana stacja eGPU do laptopa.
- **Ranking workera** (przy ograniczeniu slotów): **Quadro RTX 6000** (TU102, 24 GB, 2 sloty, blower)
  > 3090 w wersji blower > MI100 (świadomy projekt).
  - Maya na 2080 Ti 22 GB (ten sam TU102), `IK2_FLASH_TURING=1 --chunk 8192`, FP16 cache: prefill
    1900 / 2286 / 1994 tok/s przy 4K / 32K / 100K, decode 62 / 53 / 39 (project-maya `docs/INKLING2.md`).
  - RTX 3090 w Mayi: prefill ~2500 tok/s (4K i 64K), decode 110–125.
  - **V100 odradzany** przy horyzoncie 3–5 lat: R580 to ostatnia gałąź sterownika z Voltą (jeden moduł
    nvidia.ko na system blokuje też karty Ampere), CUDA 13 bez sm_70.
  - **MI100:** llama.cpp ma MFMA dla CDNA1 (MMQ int8 z NVFP4 i Q8_0, flash attention) i model `inkling2-loop`;
    fork int8-vllm (`curvedinf/int8-vllm` + `int8-aiter`) ma przepis Inkling-2-Mini (INT4 PTQR, 2–4 karty).
    Maya blokuje gfx908: `src/ik2/ik2_main.cu:8504` (obejście `IK2_UNSUPPORTED=1`) i `tools/ik2_fit.py:45`.
    Natywne jądra HIP w int8-aiter (`gemm_packed_g128_gfx908.hip`, NVFP4/Q8_0, Apache-2.0) da się przenieść,
    ale rekwantyzują w locie do INT8 (nie bezstratnie).
  - **MI50:** brak rdzeni macierzowych, słaby prefill; ROCm wymaga osobnych bibliotek rocBLAS dla gfx906.
- **Planer:** CPU + tanie karty Ampere; najlepsza wartość **RTX A4000** (16 GB, ~450 GB/s, 1 slot, blower);
  A2 (~200 GB/s) nie przyspieszy ekspertów względem RAM.
- **„Bezstratnie”** = oficjalny checkpoint (NVFP4 + MXFP8 + BF16, ok. 18 GB). Maya liczy najwierniej
  (aktywacje FP16/FP32); llama.cpp MMQ i int8-vllm kwantyzują aktywacje do int8.

## Następne kroki

1. Uruchomić v2 na pełnej paczce; wkleić podsumowanie; przejrzeć `timeline.txt` w okolicy znanego problemu.
2. Narzędzie do porównania paczek (incydent kontra reprodukcja) po ID szablonów z `templates.tsv`.
3. Pomiar kart przed zakupem: wynajem na godziny (vast.ai, RunPod; Lambda dla A10) z **syntetycznymi**
   logami o tej samej liczbie tokenów (prawdziwych logów nie wysyłać do obcych hostów);
   do przygotowania skrypt benchmarku (llama.cpp + `maya-ik2`).
4. Test jakości Inkling-2-Mini na prawdziwych logach lokalnie (3080 Ti przez eGPU albo po złożeniu EPYC-a).

## Źródła w kodzie

- project-maya (`github.com/mw00/project-maya`): `docs/INKLING2.md` (sekcja 8: Mini, AMD, Turing, V100),
  `cmake/hip_backend.cmake` (gfx908 wave64), `include/maya/hip_compat/intrinsics.hpp`, `src/ik2/`.
- llama.cpp: `ggml/src/ggml-cuda/mma.cuh` (gałęzie CDNA1), `mmq.cu` (wybór MMQ na CDNA), `fattn.cu`,
  `src/models/inkling2-loop.cpp`.
