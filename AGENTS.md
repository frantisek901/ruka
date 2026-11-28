# ruka — projektová paměť

Hobby projekt Františka Kalvase a syna Fráni: simulace toku kapky vody po hřbetu
ruky. Komunikace česky, kód a komentáře anglicky, dokumentace pro tým anglicky
( tento projekt je výjimka: `docs/` je česky, protože ho čte Fráňa).

## Rozhodnutí, která se nesmí tiše změnit

- **Kapka se pokládá**, nekapeme ji. Žádný dopad, žádný rozstřik.
- **Chlupy jsou vektorové objekty**, nikdy ne součást výškového pole. Průměr
  chlupu (0,1 mm) je pod rozlišením mřížky (0,5 mm); rasterizace by lhala.
- **YAML v `hands/` je zdroj pravdy** pro tvar ruky. Webový editor (M4) ho jen
  čte a zapisuje.
- **Meziprstní blány (`anatomy.webbing`) jsou povinné** pro rozumnou ruku. Bez
  nich padá výškové pole mezi prsty k nule a kapka by tam „propadla".
- **Kladný `tilt_deg` = konečky níž než zápěstí.** Gravitace v souřadnicích ruky
  pak míří k +x.
- **SDF znaménková konvence: kladné uvnitř.** Je to obráceně než v grafice,
  ale výškové pole se pak čte přirozeně.

## Pasti, do kterých jsem už jednou spadl

- `np.where` vyhodnocuje **obě** větve, takže indexy mimo mřížku je potřeba
  nejdřív oříznout (`np.clip`), i když je podmínka zahodí.
- Směr chlupu je **dvojitý úhel** (chlup a tentýž chlup obráceně jsou totéž).
  Míchat jednoduchý a dvojitý úhel vede k tichým chybám v rozptylu.
- SDF `sd_round_cone` má tři větve a snadno se přehodí; test proti brute force
  je jediná obrana.
- `smooth_max` pro sjednocení těles **vytahuje výšku i mimo tělo**; vyhlazovat
  se musí maskovaně (normalizovaná konvoluce).

## Konvence

- Všechny délky v milimetrech, úhly ve stupních, nic jiného.
- `_erode` a podobné pomocné funkce v testech, ne v produkčním kódu, dokud je
  nepotřebuje i model.
- Testy mají testovat **anatomické vlastnosti** (blána je vysoko, prst se zužuje,
  maska je souvislá), ne konkrétní hodnoty pixelů.
- Když se změní rozhodnutí, připsat do `docs/rozhodnuti.md` nový záznam
  s datem; nemazat starý.

## Příkazy

```bash
.venv/bin/python -m pytest              # testy
.venv/bin/ruka info hands/abstract_v1.yaml
.venv/bin/ruka render hands/abstract_v1.yaml
.venv/bin/ruka run hands/abstract_v1.yaml --mode basins --spacing 10 --seed 42
.venv/bin/ruka experiments
.venv/bin/ruka show out/results/basins
```

## Co je hotové

- M0: `docs/fyzika.md`, `docs/rozhodnuti.md`, abstraktní ruka, builder,
  tři rendery, export s manifestem.
- M1: pole chlupů — šest patternů, směrová vodivost, předpočítaný `HairTensor`.
- M2: L0 tok, experiment runner, ukládání s metadaty, mapy povodí a překryv cest.
- 85 testů, `docs/prototyp.md` s prvními čísly.

## Co následuje

- M3: L1 kapka s pinningem a ohybem chlupů
- M4: webový editor
- M5: extrakce chlupů z fotky
- M6: kalibrační trať
- M7: L2 referenční model + Quarto report
