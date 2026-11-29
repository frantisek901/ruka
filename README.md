# ruka

Simulace toku kapky vody po hřbetu ruky od zápěstí ke konečkům prstů.

Otázka projektu: **když kápnu sem, kudy poteče — a jak moc to závisí na tom, kam
kápnu, jak velkou kapku dám a jak vypadá pattern chlupů?**

Inspirace: scéna z Jurského parku, kde Malcolm kápne vodu na hřbet ruky a ptá se,
kam poteče. Deterministický systém, jehož výsledek nelze uhodnout.

Hotová je **fáze 1** (fyzikální rozbor), **abstraktní model ruky** a **první
běžící simulátor** (L0): z YAML specu vznikne výškové pole nad deskou, na něm
pole chlupů, a po něm tečou kapky. Výsledkem jsou mapy povodí a překryvy cest.

---

## Instalace

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Použití

```bash
# souhrn modelu: plocha, výšky, směr spádu
.venv/bin/ruka info hands/abstract_v1.yaml

# heatmapa, řez a 3D náhled do out/abstract_v1/
.venv/bin/ruka render hands/abstract_v1.yaml

# 200 kapek z jednoho místa -- měří rozptyl
.venv/bin/ruka run hands/abstract_v1.yaml --mode replicate -n 200 --start 40,-5 --seed 42

# mřížka startů přes celou ruku -- měří mapu povodí
.venv/bin/ruka run hands/abstract_v1.yaml --mode basins --spacing 10 --seed 42

# co je uložené pod out/results/
.venv/bin/ruka experiments
.venv/bin/ruka show out/results/basins

# testy
.venv/bin/python -m pytest

# kontrola, že čísla v dokumentaci sedí s kódem
.venv/bin/python scripts/check_docs.py
```

Výstupy:

| soubor | co to je |
|---|---|
| `out/<hand>/heatmap.png` | půdorys ruky, barva = výška nad deskou, vrstevnice po 2 mm |
| `out/<hand>/section.png` | řez kolmo na osu ruky: hřebeny prstů a sedla mezi nimi |
| `out/<hand>/hand.npz` | výškové pole k načtení v simulátoru |
| `out/<hand>/manifest.json` | hash specu i dat, statistiky, orientace — dohledatelnost |
| `out/results/<exp>/paths.png` | překryv cest z jednoho startu |
| `out/results/<exp>/basins.png` | mapa povodí: modalita, rozptyl a rozhodnost |
| `out/results/<exp>/drops.csv` | tabulka, jeden řádek na kapku |
| `out/results/<exp>/meta.json` | parametry, seed, hashe — reprodukovatelnost |

## Struktura

```
hands/          YAML specy rukou (zdroj pravdy pro tvar)
src/ruka/
  geometry/     spec → SDF → výškové pole
    sdf.py      analytické distance funkce (round box, round cone, polygon)
    spec.py     načtení a validace YAML, chybové hlášky pojmenované klíčem
    build.py    složení těla z primitiv a vyhlazení
    grid.py     mřížka, gradient, křivost, gravitační vektor
    export.py   npz + manifest s hashem
  viz/          heatmapa, řez, 3D, paths, basins
  hair/         pole chlupů: patterns.py, field.py (HairField, HairTensor)
  flow/         capillary.py (sdílená retence), l0.py, l1.py, l2.py
  experiment/   dávkové běhy: design.py, run.py, store.py
docs/           fyzika, rozhodnutí, plán
tests/          unit testy geometrie, specu a exportu
```

## Jak upravit ruku

Změň čísla v `hands/abstract_v1.yaml` (nebo `hands/realistic_v1.yaml`) a spusť
`ruka render`. Všechny rozměry jsou
v milimetrech, úhly ve stupních. Když v souboru chybí povinný klíč nebo je
hodnota nesmyslná, `ruka` vypíše, který klíč to je — ne traceback.

Klíčové prvky specu:

- `domain` — rozsah mřížky a rozlišení (0,5 mm výchozí),
- `orientation.tilt_deg` — sklon; kladný znamená konečky níž než zápěstí,
- `anatomy.palm.outline` — půdorys dlaně jako polygon,
- `anatomy.palm.grooves` — šlachy (kladná hloubka = hřeben, záporná = žlábek),
- `anatomy.webbing` — meziprstní blány; bez nich padá výškové pole mezi prsty
  k nule, což je fyzikálně špatně,
- `anatomy.fingers` — prsty jako zúžené válce, `nail_from` je zlomek délky,
  od kterého začíná nehet,
- `hairs: null` — pole chlupů, doplní se ve fázi 2.

## Dokumentace

- [docs/fyzika.md](docs/fyzika.md) — co modelujeme a proč, s odhady řádů
- [docs/modely.md](docs/modely.md) — tři úrovně modelu, jejich náklad a shoda
- [docs/rozhodnuti.md](docs/rozhodnuti.md) — devět voleb a jejich odůvodnění
- [docs/prototyp.md](docs/prototyp.md) — co umí, jak spustit, první čísla
- [docs/modely.md](docs/modely.md) — tři úrovně modelu a jak se liší
- [docs/kalibrace.md](docs/kalibrace.md) — protokol reálného pokusu
- [docs/rozhodnuti.md](docs/rozhodnuti.md) — devět voleb a jejich odůvodnění
- [docs/plan.md](docs/plan.md) — plán projektu a milníky M0–M7
- [report/ruka.qmd](report/ruka.qmd) — souvislý report (Quarto)

## Grafy kreslí R

Python nikdy nekreslí: zapíše tidy CSV do `out/fig/<name>/data/` a zavolá
`R/plots.R`, který je vykreslí ggplot2. Výhoda je, že čísla pod každým obrázkem
jdou otevřít v tabulkovém procesoru, a že graf jde předělat bez spuštění
simulace.

Potřebuješ `Rscript` v PATH a balíčky `ggplot2`, `patchwork`, `scales`,
`jsonlite`. Když R chybí, `ruka render` to řekne a skončí s chybou 3; datové
tabulky zůstanou zapsané.

## Tři úrovně modelu

- **L0** (`flow/l0.py`) — kapka jako bod, náhodná procházka se směrovou cenou
  chlupů. Rychlé, tisíce běhů. Parametr `beta` je volný.
- **L1** (`flow/l1.py`) — kapka jako tuhé těleso s kontaktní plochou a silovou
  bilancí. Fyzikální konstanty, žádné `beta`.
- **L2** (`flow/l2.py`) — kapka jako pole tloušťky s tlakovým potenciálem.
  Nejdražší, slouží jako reference na hladkém svahu. Chlupy neumí.

```bash
ruka compare hands/realistic_v1.yaml --models L0 L1 L2 -n 4
```

Podrobnosti a naměřená čísla: [docs/modely.md](docs/modely.md).

## Další příkazy

```bash
ruka serve hands/realistic_v1.yaml          # editor ruky v prohlížeči
ruka extract foto.png --px-per-mm 12        # pattern chlupů z fotky
ruka calibrate hands/realistic_v1.yaml \
  --frames frames/*.png --px-per-mm 4       # měření vs simulace
quarto render report/ruka.qmd               # report
```

## Omezení, která je dobré mít na paměti

Výškové pole má rozlišení 0,5 mm, ale průměr chlupu je 0,1 mm. **Chlupy proto
nikdy nebudou součástí výškového pole** — jsou to vektorové objekty působící
silami na kontaktní linii. Model umí říct „kudy poteče", ne „jak vypadá
kontaktní linie kolem jednoho chlupu".

Simulátor L1 (fáze 3) je fenomenologická silová bilance, ne Navier–Stokes.
Výsledky je potřeba číst s tímto vědomím.
