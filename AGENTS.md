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
- **Poloha kapky se musí vést spojitě**, ne po pixelech. Posun 0,04 mm se
  zaokrouhlí na nulu a kapka je hlášena jako přilepená, i když silová bilance
  říká, že se hýbe. Stalo se to v L1 i v L2.
- **Dvě úrovně modelu musí mít retenci odvozenou jednou** (`flow/capillary.py`).
  Dvě nezávislá odvození se rozejdou faktorem řádu 4 a srovnání pak neměří
  fyziku, ale algebru.
- **Kapilární gradient na 0,5 mm mřížce je 49× strmější než hydrostatický.**
  Explicitní schéma s ním kapku roztrhne; používá se jen pro tvar, ne pro tok.
- **Čísla v dokumentaci zastarají tiše.** Dvě tabulky měly hodnoty bez
  faktoru π ještě po sjednocení retence. `scripts/check_docs.py` je
  přepočítává a běží v pytestu; po změně konstanty ho pusť.
- **Ruce mají různá čísla.** Stejný start na abstraktní a realistické ruce vede
  na opačnou stranu. V dokumentaci vždycky piš, na které ruce je měření.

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
.venv/bin/python scripts/check_docs.py  # čísla v dokumentaci vs kód
.venv/bin/ruka info hands/abstract_v1.yaml
.venv/bin/ruka render hands/abstract_v1.yaml
.venv/bin/ruka run hands/abstract_v1.yaml --mode basins --spacing 10 --seed 42
.venv/bin/ruka experiments
.venv/bin/ruka show out/results/basins
.venv/bin/ruka compare hands/realistic_v1.yaml --models L0 L1 L2 -n 4
```

## Co je hotové

- M0: `docs/fyzika.md`, `docs/rozhodnuti.md`, abstraktní ruka, builder,
  tři rendery, export s manifestem.
- M1: pole chlupů — šest patternů, směrová vodivost, předpočítaný `HairTensor`.
- M2: L0 tok, experiment runner, ukládání s metadaty, mapy povodí a překryv cest.
- M3: L1 (silová bilance) a L2 (tlakový potenciál) jako samostatné moduly,
  `ruka compare`, sdílená retence v `flow/capillary.py`.
- Realistická ruka `hands/realistic_v1.yaml`: ohnuté prsty, klouby, bulky.
- Grafy kreslí R/ggplot2; Python jen zapisuje CSV do `out/fig/*/data/`.
- 210 testů, `docs/prototyp.md` a `docs/modely.md` s naměřenými čísly.
- M4: webový editor (`ruka serve`), validace před zápisem.
- M5: extrakce chlupů z fotky (structure tensor, šumová podlaha).
- M6: kalibrační trať (`ruka calibrate`, Fréchetova vzdálenost).
- M7: `report/ruka.qmd` -- Quarto report pro Fráňu.

## Kde začít po delší pauze

`docs/stav-na-konci-dne_2026-11-29.md` má stav projektu, příkazy pro ověření,
seznam pastí a co dělat dál. Přečti ho první, pak tenhle soubor.

## Mapa dokumentace

| soubor | co v něm je | pro koho |
|---|---|---|
| `docs/stav-na-konci-dne_2026-11-29.md` | stav k 29. 11., jak začít, co dál | kdokoli po pauze |
| `docs/fyzika.md` | co modelujeme a proč, odvození, meze | František, Fráňa |
| `docs/modely.md` | tři úrovně, naměřená čísla, srovnání | František |
| `docs/rozhodnuti.md` | devět voleb a jejich odůvodnění | František |
| `docs/prototyp.md` | co běží, jak spustit, první čísla | kdokoli |
| `docs/kalibrace.md` | protokol reálného pokusu | František, Fráňa |
| `docs/plan.md` | plán a milníky | František |
| `report/ruka.qmd` | souvislý text projektu | Fráňa |

## Grafy

**Nikdy nekreslit v Pythonu**, když jde o výstup pro člověka. Python zapíše tidy
CSV, `R/plots.R` vykreslí ggplot2. Matplotlib renderery ve `viz/` zůstávají jen
jako záložní cesta pro testy a pro případ, že R není po ruce.

## Co následuje

- Reálná kalibrace: protokol je hotový, chybí video.
- Ověření L1 proti L2 na víc než jednom svahu.
- Zrychlit L2 (2,8 s/kapku) zúžením domény na okolí kapky.
