# Stav na konci dne 2026-11-29

Poznámka pro novou relaci. Cíl: aby šlo začít s čistou hlavou a nic
nechybělo. Když budeš pokračovat, přečti tenhle soubor první, pak
`AGENTS.md`.

---

## Kde jsme

**Hotové všechny milníky M0–M7.** 240 testů, 30 commitů, vše pushnuté
(`main...origin/main`, nic necommitaného).

| co | stav |
|---|---|
| abstraktní + realistická ruka z YAML | hotovo |
| pole chlupů, 6 patternů, směrová vodivost | hotovo |
| L0 (bod), L1 (silová bilance), L2 (pole tloušťky) | hotovo |
| experimenty, mapy povodí, srovnání modelů | hotovo |
| webový editor ruky | hotovo |
| extrakce chlupů z fotky | hotovo, ověřeno jen synteticky |
| kalibrační trať | připravená, **chybí reálné video** |
| Quarto report | hotovo |

## Nejsilnější výsledky

**Rozcestí na hřebeni prstu.** Kapka na temeno prostředníčku se rozdělí. Bez
chlupů 0,53 : 0,47 (symetrie), s `distal` 0,69 : 0,31, s `poisson` 0,22 : 0,78.
Ověřeno na pěti seedech po 150 kapkách — rozsahy mezi seedy se nepřekrývají
(0,47–0,55 / 0,65–0,71 / 0,17–0,23). Hřeben je nestabilní rovnováha a chlupy
rozhodují, kterou stranu si kapka vybere.

**Pattern mění předvídatelnost, ne cíl.** 30 startů × 8 replik, šest patternů:
`vortex` 23 % nejistých startů, `aligned` 27 %, `distal` 33 %, `radial` 37 %,
`feather` 40 %, `poisson` 43 %. Rozdíl je větší než šum mezi seedy.

**Většina kapek na ruce uvízne.** R = 6 mm: L1 14 z 57 uvízne, L2 21 z 26.
L0 neumí uvíznout vůbec — náhodná procházka po mřížce nikdy nemá důvod stát.

**L1 a L2 se shodnou, ZDA se kapka pohne (33/36 = 92 %), ne jak daleko
(L2 ujede medián 9 % L1).** Strukturální rozdíl mezi tuhým tělesem a polem
tloušťky, ne chyba. Do kalibrace je správná formulace „většina uvízne", ne
procento.

**Rozlišení mřížky mění dráhu, ne osud.** 0,5 vs 0,25 mm: rozdělení konců
skoro stejné (367 vs 370 kapek bokem prstu), ale medián délky 54 → 90 mm.
L0 délka cesty nekonverguje; srovnávat jde jen rozdělení konců.

## Co je potřeba od Františka

1. **Reálné video kapky.** Protokol je v `docs/kalibrace.md`, tracker běží
   (`ruka calibrate`). Bez něj jsou všechna čísla čísla modelu, ne ruky.
2. **Rozhodnout, kterému modelu věřit u „jak daleko".** Rozdíl 9 % se nedá
   rozhodnout bez měření — buď L1 potřebuje tření, nebo L2 setrvačnost.

## Jak začít v nové relaci

```bash
cd ~/dev/github/ruka
git pull                                  # případné změny odjinud
.venv/bin/python -m pytest -q             # má projít 240 testů
.venv/bin/python scripts/check_docs.py    # čísla v dokumentaci vs kód
```

`.venv` je v repu ignorované a musí existovat. Když chybí:

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

Grafy kreslí **R**, ne Python. Potřebuje `Rscript` v PATH a balíčky
`ggplot2`, `patchwork`, `scales`, `jsonlite`. Python zapisuje tidy CSV do
`out/fig/<name>/data/` a volá `R/plots.R`.

## Mapa dokumentace

| soubor | co v něm je |
|---|---|
| `AGENTS.md` | projektová paměť: rozhodnutí, pasti, konvence |
| `docs/stav-na-konci-dne_2026-11-29.md` | tento soubor |
| `docs/fyzika.md` | co modelujeme a proč, odvození, meze |
| `docs/modely.md` | tři úrovně, naměřená čísla, srovnání |
| `docs/rozhodnuti.md` | devět voleb a jejich odůvodnění |
| `docs/prototyp.md` | co běží, jak spustit, první čísla |
| `docs/kalibrace.md` | protokol reálného pokusu |
| `docs/plan.md` | původní plán + záznam odchylek |
| `report/ruka.qmd` | souvislý report pro Fráňu |

## Struktura kódu

```
hands/            abstract_v1.yaml, realistic_v1.yaml  (zdroj pravdy pro tvar)
src/ruka/
  geometry/       spec.py (YAML→dataclasses) → build.py (SDF→výškové pole)
                  → grid.py (gradient, křivost, gravitace) → export.py
  hair/           field.py (HairField, HairTensor), patterns.py, extract.py
  flow/           capillary.py (sdílená retence!), l0.py, l1.py, l2.py
  experiment/     design.py, run.py, store.py, compare.py
  calibrate/      track.py, compare.py
  web/            server.py  (editor, jen standardní knihovna)
  viz/            heatmap.py, section.py, surface3d.py, paths.py, basins.py,
                  tables.py (CSV pro R), rplot.py (volá R/plots.R)
  cli.py
scripts/          check_docs.py, pattern_experiment.py, slope_sweep.py
R/plots.R         ggplot2 grafy: heatmap, paths, basins, section, comparison,
                  patterns, hair, calibration
tests/            240 testů
```

## Příkazy

```bash
.venv/bin/python -m pytest
.venv/bin/python scripts/check_docs.py
.venv/bin/ruka info hands/realistic_v1.yaml
.venv/bin/ruka render hands/realistic_v1.yaml
.venv/bin/ruka run hands/realistic_v1.yaml --mode basins --spacing 12 \
    --replicates 8 --seed 42 --name muj_bez
.venv/bin/ruka run hands/realistic_v1.yaml --mode replicate -n 200 \
    --start 40,-5
.venv/bin/ruka run hands/realistic_v1.yaml --mode basins --model L1 \
    --drop-radius 6
.venv/bin/ruka compare hands/realistic_v1.yaml --models L0 L1 L2 -n 4
.venv/bin/ruka serve hands/realistic_v1.yaml      # editor na 127.0.0.1:8765
.venv/bin/ruka experiments
.venv/bin/ruka show out/results/<name>
quarto render report/ruka.qmd
```

## Pasti, do kterých jsem už spadl

Zapsané i v `AGENTS.md`, tady zkráceně, protože každá z nich jednou
vypadala jako fyzikální výsledek:

- **`np.where` vyhodnocuje obě větve.** Indexy mimo mřížku se musí oříznout
  (`np.clip`), i když je podmínka zahodí.
- **Poloha kapky se musí vést spojitě**, ne po pixelech. Posun 0,04 mm se
  zaokrouhlí na nulu a kapka je hlášena jako přilepená, přitom silová bilance
  říká, že se hýbe. Stalo se v L1 i v L2.
- **Dvě úrovně modelu musí mít retenci odvozenou jednou**
  (`flow/capillary.py`). Dvě nezávislá odvození se rozejdou faktorem ~4 a
  srovnání pak neměří fyziku, ale algebru.
- **Kapilární gradient na 0,5 mm mřížce je 49× strmější než hydrostatický.**
  Explicitní schéma s ním kapku roztrhne. Používá se jen pro tvar, ne pro tok.
- **Směr chlupu je dvojitý úhel** (chlup a tentýž obráceně jsou totéž).
  Míchat jednoduchý a dvojitý úhel vede k tichým chybám.
- **`smooth_max` vytahuje výšku i mimo tělo.** Vyhlazovat se musí maskovaně
  (normalizovaná konvoluce).
- **Čísla v dokumentaci zastarají tiše.** Dvě tabulky měly hodnoty bez
  faktoru π ještě po sjednocení retence. `scripts/check_docs.py` je
  přepočítává a běží v pytestu.
- **Ruce mají různá čísla.** Stejný start na abstraktní a realistické ruce vede
  na opačnou stranu. V dokumentaci vždycky piš, na které ruce je měření.

## Co by dávalo smysl dělat dál

V pořadí podle užitečnosti:

1. **Kalibrace.** Čeká na video. Protokol hotový, tracker otestovaný na
   syntetických snímcích, chybí reálná data.
2. **L1 s třením.** Přidat disipaci, aby se kapka po kousku mohla zastavit
   jako v L2. Rozhodlo by to spor o „jak daleko" a je to malá změna
   v `flow/l1.py` (ubírat hybnost úměrně ujeté dráze).
3. **Ověřit L1 vs L2 na víc než jednom svahu** — `scripts/slope_sweep.py` už
   devět sklonů umí; chtělo by to ještě nerovný povrch bez chlupů.
4. **Ruční obtahování chlupů** v ROI jako záloha k `extract.py`, až bude
   skutečná fotka.
5. **L2 na reálné ruce s chlupy** — nejde, dokud L2 chlupy neumí. Buď to
   nechat, nebo napsat třetí model, který je umí. Zatím to nepovažuju za
   potřebné.

## Otevřené otázky, na které nemám odpověď

- Je „chlupy zvyšují předvídatelnost" vlastnost modelu, nebo ruky? Rozhodne
  kalibrace.
- Kolik je skutečná hystereze na kůži? Používám 0,4 z literatury, ale
  rozptyl v literatuře je velký.
- Má smysl modelovat slepování chlupů? V L0 by bylo nekonzistentní s energií
  kroku, v L1 na něj zatím není rozpočet.
